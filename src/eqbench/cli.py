"""CLI entry point for equipment-ts-benchmark (`eqbench`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from eqbench.fetch import default_cache_dir, fetch_dataset, load_manifest
from eqbench.models import (
    allowed_models,
    forecast_chronos3,
    forecast_ridge,
    forecast_timestral,
    load_models_manifest,
    zscore_with_context,
)
from eqbench.score import score_probabilistic_horizon

SMARTEOLE_SPLIT = "2020-04-06 00:00:00"
SMARTEOLE_COVS = ("wind_speed", "blade_1_pitch_angle", "generator_speed", "temperature", "nacelle_position")


def _run_smarteole(zip_path: Path, side: str, apache_only: bool, out_csv: Path, step: int = 1440) -> pd.DataFrame:
    import time

    from eqbench.models import forecast_persistence, forecast_poly3_ridge
    from eqbench.score import score_max_head

    usecols = ["time"] + [f"{sig}_{k}_avg" for k in range(1, 8) for sig in ("active_power",) + SMARTEOLE_COVS]
    with zipfile.ZipFile(zip_path) as z:
        with z.open("SMARTEOLE-WFC-open-dataset/SMARTEOLE_WakeSteering_SCADA_1minData.csv") as f:
            df = pd.read_csv(f, usecols=usecols)
    ts_utc = pd.to_datetime(df["time"], utc=True)
    split_utc = pd.Timestamp(SMARTEOLE_SPLIT, tz="UTC")
    df = df.assign(_ts=ts_utc).sort_values("_ts").reset_index(drop=True)
    df = df[df["_ts"] < split_utc] if side == "known" else df[df["_ts"] >= split_utc]
    df = df.drop(columns="_ts").reset_index(drop=True)

    max_ctx, horizon = 2048, 60
    origins = []
    times = df["time"].to_numpy()
    for k in range(1, 8):
        y = df[f"active_power_{k}_avg"].to_numpy(dtype=np.float64)
        X = np.stack([df[f"{c}_{k}_avg"].to_numpy(dtype=np.float64) for c in SMARTEOLE_COVS], axis=0)
        for o in range(max_ctx, len(df) - horizon, step):
            yw = y[o - max_ctx:o + horizon]
            Xw = X[:, o - max_ctx:o + horizon]
            if np.isfinite(yw).all() and np.isfinite(Xw).all():
                origins.append((f"SMV{k}", str(times[o - 1]), yw.astype(np.float32), Xw.astype(np.float32)))

    ctx2048 = [o[2][:2048] for o in origins]
    y_trues = [o[2][2048:] for o in origins]
    peaks = [float(np.max(y)) for y in y_trues]
    covs2048 = [np.stack([zscore_with_context(o[3][c], 2048) for c in range(len(SMARTEOLE_COVS))], axis=0) for o in origins]
    covs2048_map = [{cname: arr[c] for c, cname in enumerate(SMARTEOLE_COVS)} for arr in covs2048]
    ctx512 = [o[2][1536:2048] for o in origins]
    covs512 = [np.stack([zscore_with_context(o[3][c][1536:2108], 512) for c in range(len(SMARTEOLE_COVS))], axis=0) for o in origins]
    covs512_map = [{cname: arr[c] for c, cname in enumerate(SMARTEOLE_COVS)} for arr in covs512]

    results: list[dict] = []

    def record(label: str, q_all: np.ndarray, sec_per: float, max_only: bool = False) -> None:
        for i, (turb, ts, _, _) in enumerate(origins):
            m = score_max_head(peaks[i], q_all[i]) if max_only else score_probabilistic_horizon(y_trues[i], q_all[i])
            # The measured peak (peaks[i]) is used for scoring but not written: results carry errors only,
            # so the public results contain no measured values from the dataset.
            results.append({"model": label, "turbine": turb, "origin_time": ts,
                            **m, "secs_per_origin": round(sec_per, 4)})

    def timed(label: str, fn, max_only: bool = False) -> None:
        t0 = time.time()
        q = fn()
        record(label, q, (time.time() - t0) / max(1, len(origins)), max_only=max_only)

    timed("persistence", lambda: forecast_persistence(ctx2048, horizon))
    timed("ridge_pf_c512", lambda: forecast_ridge(ctx512, covs512, horizon))
    timed("ridge_pf_c2048", lambda: forecast_ridge(ctx2048, covs2048, horizon))
    timed("poly3_ridge_pf_c2048", lambda: forecast_poly3_ridge(ctx2048, covs2048, horizon))
    timed("chronos3-small_uni_c512", lambda: forecast_chronos3("chronos3-small", ctx512, horizon, apache_only=apache_only))
    timed("chronos3-small_pf_c512", lambda: forecast_chronos3("chronos3-small", ctx512, horizon, past_future_covs=covs512_map, apache_only=apache_only))
    timed("chronos3-small_pf_c2048", lambda: forecast_chronos3("chronos3-small", ctx2048, horizon, past_future_covs=covs2048_map, apache_only=apache_only))
    timed("chronos3-base_pf_c2048", lambda: forecast_chronos3("chronos3-base", ctx2048, horizon, past_future_covs=covs2048_map, apache_only=apache_only))
    timed("chronos3-base_pf_c2048_max", lambda: forecast_chronos3("chronos3-base", ctx2048, horizon, past_future_covs=covs2048_map, aggregation="max", apache_only=apache_only), max_only=True)
    if not apache_only:
        timed("timestral_uni_c512", lambda: forecast_timestral(ctx512, horizon, apache_only=False))
        timed("timestral_pf_c2048", lambda: forecast_timestral(ctx2048, horizon, known_covs=covs2048, apache_only=False))

    out_df = pd.DataFrame(results)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, float_format="%.6f")
    summ = out_df.groupby("model")[["mae", "peak_ae", "cov80", "cov98", "width80", "above_q90", "above_q99", "secs_per_origin"]].mean().round(3)
    summ.insert(0, "origins", out_df.groupby("model").size())
    summ.to_csv(out_csv.with_name(out_csv.stem + "-summary.csv"), float_format="%.3f", na_rep="")
    print(summ.to_string())
    return out_df


def _verify_battery(classes_csv: Path, reference_csv: Path) -> None:
    """Development check: every cell class must equal the reference evaluation's."""
    import csv as _csv
    with open(classes_csv, newline="") as f:
        mine = {(r["lab"], r["method"], r["unit"]): (r["class"], r["t_issue"], r["lead"]) for r in _csv.DictReader(f)}
    with open(reference_csv, newline="") as f:
        ref = {(r["lab"], r["method"], r["unit"]): (r["class"], r["t_issue"], r["lead"]) for r in _csv.DictReader(f)}
    common = set(mine) & set(ref)
    diff = [k for k in sorted(common) if mine[k] != ref[k]]
    only_mine = sorted(set(mine) - set(ref))
    only_ref = sorted(set(ref) - set(mine))
    print(f"verify: {len(common)} common cell-method rows, {len(diff)} differing, "
          f"{len(only_mine)} only here, {len(only_ref)} only in reference")
    for k in diff[:10]:
        print("  DIFF", k, mine[k], ref[k])
    if diff or only_mine or only_ref:
        raise SystemExit("verification failed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eqbench", description="Reproducible equipment time-series benchmark CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List available public datasets and pinned model checkpoints")

    p_fetch = sub.add_parser("fetch", help="Download and SHA-256 verify a public dataset")
    p_fetch.add_argument("dataset", choices=sorted(load_manifest()))
    p_fetch.add_argument("--cache-dir", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run a benchmark task")
    p_run.add_argument("--task", choices=["smarteole", "battery"], default="smarteole")
    p_run.add_argument("--dataset", choices=["smarteole-wind-farm-control"], default="smarteole-wind-farm-control")
    p_run.add_argument("--side", choices=["known", "held"], default="held")
    grp = p_run.add_mutually_exclusive_group()
    grp.add_argument("--apache-only", action="store_true", default=True, help="Run Apache-2.0 checkpoints only (default)")
    grp.add_argument("--all", dest="apache_only", action="store_false", help="Include Modified-MIT Timestral-209M (<$20M/mo)")
    p_run.add_argument("--zip", type=Path, default=None, help="Path to SMARTEOLE-WFC-open-dataset.zip")
    p_run.add_argument("--out", type=Path, default=Path("results/smarteole-held.csv"))
    p_run.add_argument("--data-dir", type=Path, default=None, help="Battery raw-file directory (default: the fetch cache)")
    p_run.add_argument("--out-dir", type=Path, default=Path("results"), help="Battery tables directory")
    p_run.add_argument("--verify", type=Path, default=None, help="Optional cell-grain classes CSV to compare against (development check)")

    args = ap.parse_args(argv)
    if args.cmd == "list":
        print(json.dumps({"datasets": list(load_manifest().keys()), "apache_models": allowed_models(True), "all_models": list(load_models_manifest().keys())}, indent=2))
        return 0
    if args.cmd == "fetch":
        paths = fetch_dataset(args.dataset, cache_dir=args.cache_dir)
        for p in paths:
            print(p)
        return 0
    if args.cmd == "run":
        if args.task == "battery":
            from eqbench.battery_run import run as run_battery
            data_dir = args.data_dir or default_cache_dir()
            paths = run_battery(data_dir, args.out_dir, apache_only=args.apache_only)
            if args.verify:
                _verify_battery(paths["classes"], args.verify)
            return 0
        zpath = args.zip or (default_cache_dir() / "smarteole-wind-farm-control" / "SMARTEOLE-WFC-open-dataset.zip")
        if not zpath.exists():
            paths = fetch_dataset("smarteole-wind-farm-control")
            zpath = paths[0]
        df = _run_smarteole(zpath, args.side, args.apache_only, args.out)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
