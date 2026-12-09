"""Model wrappers with strict walk-forward leakage guards and explicit license filtering."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ROOT = Path(__file__).resolve().parents[2]
MODELS_MANIFEST = ROOT / "manifests" / "models.json"
DEFAULT_LEVELS = (0.01, 0.1, 0.5, 0.9, 0.99)


def load_models_manifest() -> dict[str, dict[str, Any]]:
    return json.loads(MODELS_MANIFEST.read_text(encoding="utf-8"))


def allowed_models(apache_only: bool = True) -> list[str]:
    manifest = load_models_manifest()
    if apache_only:
        return [k for k, v in manifest.items() if v.get("apache_only", False)]
    return list(manifest.keys())


def check_license_gate(model_id: str, apache_only: bool) -> dict[str, Any]:
    manifest = load_models_manifest()
    if model_id not in manifest:
        raise ValueError(f"Unknown model {model_id!r}. Known: {sorted(manifest)}")
    spec = manifest[model_id]
    if apache_only and not spec.get("apache_only", False):
        raise PermissionError(
            f"Model {model_id!r} ({spec['license']}) is excluded under --apache-only. "
            "Pass --all only if you/your organization satisfy its license terms."
        )
    return spec


def zscore_with_context(arr: np.ndarray, ctx_len: int) -> np.ndarray:
    ref = arr[:ctx_len]
    mu = float(np.mean(ref))
    sd = float(np.std(ref))
    if sd < 1e-6:
        sd = 1.0
    return (arr - mu) / sd


def forecast_chronos3(
    model_id: str,
    targets: list[np.ndarray],
    horizon: int,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    past_future_covs: list[dict[str, np.ndarray]] | None = None,
    aggregation: str | None = None,
    apache_only: bool = True,
    batch_size: int = 64,
    threads: int = 8,
) -> np.ndarray:
    """Run Amazon Chronos-3 with mandatory cross_learning=False to prevent batch leakage."""
    spec = check_license_gate(model_id, apache_only=apache_only)
    import torch
    from chronos import Chronos3Pipeline

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    pipe = Chronos3Pipeline.from_pretrained(spec["repo"], revision=spec["revision"], device_map="cpu")
    if past_future_covs is None:
        inputs = [torch.tensor(np.asarray(y, dtype=np.float32)) for y in targets]
    else:
        inputs = []
        for y, cov_map in zip(targets, past_future_covs):
            ctx_len = len(y)
            past = {k: np.asarray(v[:ctx_len], dtype=np.float32) for k, v in cov_map.items()}
            fut = {k: np.asarray(v[ctx_len:ctx_len + horizon], dtype=np.float32) for k, v in cov_map.items()}
            inputs.append({"target": np.asarray(y, dtype=np.float32), "past_covariates": past, "future_covariates": fut})

    kw: dict[str, Any] = {"cross_learning": False, "batch_size": batch_size}
    if aggregation is not None:
        kw["aggregation"] = aggregation
    q_list, _ = pipe.predict_quantiles(inputs, prediction_length=horizon, quantile_levels=list(levels), **kw)
    if aggregation is not None:
        return np.stack([np.sort(np.asarray(x[0].float().numpy()).reshape(-1)) for x in q_list])
    return np.stack([np.sort(np.asarray(x[0].float().numpy()), axis=-1) for x in q_list])


def forecast_timestral(
    targets: list[np.ndarray],
    horizon: int,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    known_covs: list[np.ndarray] | None = None,
    apache_only: bool = True,
    batch_size: int = 32,
    threads: int = 8,
) -> np.ndarray:
    """Run Mistral Timestral-209M in equal-length batches; the library left-pads to patch
    multiples with masked (unobserved) zeros, and attention stays within each series."""
    spec = check_license_gate("timestral", apache_only=apache_only)
    import torch
    import timestral

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = timestral.TimestralForecaster.from_pretrained(spec["repo"], revision=spec["revision"], device="cpu")
    out = np.zeros((len(targets), horizon, len(levels)), dtype=float)
    groups: dict[int, list[int]] = {}
    for i, y in enumerate(targets):
        groups.setdefault(len(y), []).append(i)
    for _, idxs in groups.items():
        for start in range(0, len(idxs), batch_size):
            chunk = idxs[start:start + batch_size]
            batch = np.stack([np.asarray(targets[i], dtype=np.float32) for i in chunk])
            kw: dict[str, Any] = {}
            if known_covs is not None:
                kw["known_covariates"] = np.stack([np.asarray(known_covs[i], dtype=np.float32) for i in chunk])
            fc = model.forecast(batch, prediction_length=horizon, **kw)
            lvls = list(fc.quantile_levels)
            pick = [min(range(len(lvls)), key=lambda j: abs(lvls[j] - l)) for l in levels]
            if any(abs(lvls[j] - l) > 1e-6 for j, l in zip(pick, levels)):
                raise ValueError(f"Timestral levels {lvls} missing requested {levels}")
            q = np.asarray(fc.quantiles, dtype=float)
            if q.ndim == 4:
                q = q[:, 0]
            q = np.sort(q[:, :horizon, :][:, :, pick], axis=-1)
            for j, orig in enumerate(chunk):
                out[orig] = q[j]
    return out


def forecast_persistence(targets: list[np.ndarray], horizon: int) -> np.ndarray:
    """Plain rival: last value carried forward, spread from the last 512 step-to-step changes."""
    z = np.array([-2.326348, -1.281552, 0.0, 1.281552, 2.326348])
    h = np.sqrt(np.arange(1, horizon + 1))
    out = np.zeros((len(targets), horizon, len(z)), dtype=float)
    for i, y in enumerate(targets):
        y = np.asarray(y)
        sd = float(np.std(np.diff(y[-512:])))
        out[i] = float(y[-1]) + np.outer(sd * h, z)
    return out


def forecast_poly3_ridge(
    targets: list[np.ndarray],
    known_covs: list[np.ndarray],
    horizon: int,
    lam: float = 10.0,
) -> np.ndarray:
    """Plain nonlinear rival of the same cubic shape: ridge on z, z^2, z^3 of each covariate."""
    z = np.array([-2.326348, -1.281552, 0.0, 1.281552, 2.326348])
    out = np.zeros((len(targets), horizon, len(z)), dtype=float)
    for i, (yc, X_full) in enumerate(zip(targets, known_covs)):
        ctx_len = len(yc)
        feats_c, feats_h = [np.ones(ctx_len)], [np.ones(horizon)]
        for c in range(X_full.shape[0]):
            zs = zscore_with_context(X_full[c], ctx_len)
            for block, sl in ((feats_c, slice(0, ctx_len)), (feats_h, slice(ctx_len, ctx_len + horizon))):
                zz = zs[sl]
                block.extend([zz, zz ** 2, zz ** 3])
        Xc = np.column_stack(feats_c)
        Xh = np.column_stack(feats_h)
        eye = np.eye(Xc.shape[1])
        eye[0, 0] = 0.0
        b = np.linalg.solve(Xc.T @ Xc + lam * eye, Xc.T @ yc)
        s = float(np.sqrt(np.mean((yc - Xc @ b) ** 2)))
        mu = Xh @ b
        out[i] = mu[:, None] + s * z[None, :]
    return out


def forecast_ridge(
    targets: list[np.ndarray],
    known_covs: list[np.ndarray],
    horizon: int,
    lam: float = 1.0,
) -> np.ndarray:
    """Plain rival: ridge regression fitted on z-scored context covariates, applied to horizon covariates."""
    z = np.array([-2.326348, -1.281552, 0.0, 1.281552, 2.326348])
    out = np.zeros((len(targets), horizon, len(z)), dtype=float)
    for i, (yc, X_full) in enumerate(zip(targets, known_covs)):
        ctx_len = len(yc)
        Xc = np.column_stack([np.ones(ctx_len)] + [X_full[c, :ctx_len] for c in range(X_full.shape[0])])
        Xh = np.column_stack([np.ones(horizon)] + [X_full[c, ctx_len:ctx_len + horizon] for c in range(X_full.shape[0])])
        eye = np.eye(Xc.shape[1])
        eye[0, 0] = 0.0
        b = np.linalg.solve(Xc.T @ Xc + lam * eye, Xc.T @ yc)
        s = float(np.sqrt(np.mean((yc - Xc @ b) ** 2)))
        mu = Xh @ b
        out[i] = mu[:, None] + s * z[None, :]
    return out
