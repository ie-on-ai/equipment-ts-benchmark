"""Frozen-protocol battery early-warning benchmark on three public cell datasets.

Reproduces the authors' operating point of 2026-11-28 exactly: evaluation points every
10 cycles from cycle 100, context at most the last 1024 cycles, horizon 100 cycles, a
warning issued once the median forecast is below the limit at 2 points in a row, and
notice (life minus issue point) of at least 20 cycles. Classes: early > 100, in time
20..100, late < 20, missed never. Contexts and forecast quantiles are rounded to 6
decimals exactly as the authors' runner wrote them, so borderline warnings reproduce.

Loaders read only the public raw files (MATR MATLAB v7.3 structs, HUST pickles through
an allow-list unpickler, Tongji per-cycle CSVs inside the official zips).
"""

from __future__ import annotations

import csv
import io
import pickle
import zipfile
from pathlib import Path

import h5py
import numpy as np

from eqbench.score import classify_early_warning

T0, STEP, HORIZON, LEAD_MIN, PERSIST, CONTEXT_MAX = 100, 10, 100, 20, 2, 1024
LEVELS = (0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99)
BATCH_SIZE = 128
MATR_EOL_AH, MATR_STOP_AH = 0.88, 0.89
TJ_NOMINAL_MAH = {"NCA": 3500.0, "NCM": 3500.0, "NCM+NCA": 2500.0}
TJ_EOL_FRAC = 0.80
MATR_BATCHES = ("2017-05-12", "2017-06-30", "2018-04-12")
# Note: the source paper's loading code drops a few cells ("do not reach 80% capacity",
# "noisy channels"); this benchmark keeps every cell of the public files and reports the
# ones without an end of life (censored) apart, as the authors' evaluation did.
TJ_ZIP = {"NCA": "Dataset_1_NCA_battery.zip",
          "NCM": "Dataset_2_NCM_battery.zip",
          "NCM+NCA": "Dataset_3_NCM_NCA_battery.zip"}


def _r6(v: float) -> float:
    """The authors' runner wrote contexts and quantiles with %.6f; mirror it."""
    return float(f"{float(v):.6f}")


def warn_points(life_k: int | None) -> list[int]:
    if life_k is None or life_k - 1 < T0:
        return []
    return list(range(T0, life_k, STEP))


def context(q: list[float], t: int) -> np.ndarray:
    a = max(1, t - CONTEXT_MAX + 1)
    return np.asarray([_r6(v) for v in q[a - 1:t]], dtype=np.float32)


def life_from_q(q: list[float], limit: float, stop: float | None) -> int | None:
    for i, v in enumerate(q):
        if v < limit:
            return i + 1
    if stop is not None and q and q[-1] < stop:
        return len(q) + 1
    return None


# ---- MATR (MATLAB v7.3) ----

def _char_text(f, ref) -> str:
    return "".join(chr(int(c)) for c in np.asarray(f[ref][()]).ravel())


def _string_text(f, ref) -> str:
    meta = np.asarray(f[ref][()]).ravel()
    if f[ref].attrs.get("MATLAB_class") != b"string" or int(meta[0]) != 0xDD000000:
        raise ValueError("not a MATLAB string object")
    mcos = np.asarray(f["#subsystem#"]["MCOS"][()]).ravel()
    d = np.asarray(f[mcos[int(meta[4]) + 1]][()], dtype=np.uint64).ravel()
    ndims = int(d[1])
    n = int(d[2 + ndims])
    return "".join(chr(int(c)) for c in d[3 + ndims:].view(np.uint16)[:n])


def matr_census(path: Path) -> list[dict]:
    with h5py.File(path, "r") as f:
        b = f["batch"]
        refs = {k: np.asarray(b[k][()]).ravel() for k in ("barcode", "channel_id", "policy_readable")}
        return [{"index": i,
                 "barcode": _string_text(f, refs["barcode"][i]),
                 "channel": _string_text(f, refs["channel_id"][i]),
                 "policy": _char_text(f, refs["policy_readable"][i])}
                for i in range(len(refs["barcode"]))]


def matr_series(parts: list[tuple[str, int, Path]]) -> list[float]:
    """One unit's discharge capacity: placeholder rows dropped, parts joined in order."""
    q: list[float] = []
    for _batch, index, path in parts:
        with h5py.File(path, "r") as f:
            summ = np.asarray(f["batch"]["summary"][()]).ravel()
            g = f[summ[index]]
            cols = {k: np.asarray(g[k][()], dtype=float).ravel() for k in g.keys()}
        n = len(cols["cycle"])
        for i in range(n):
            if cols["IR"][i] == 0 and cols["QCharge"][i] == 0 and cols["QDischarge"][i] == 0 and cols["Tavg"][i] == 0:
                continue  # the source's missing cycle 1
            q.append(float(cols["QDischarge"][i]))
    return q


# ---- HUST (pickles, allow-list unpickler) ----

_ALLOWED = {
    ("numpy.core.multiarray", "scalar"), ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
    ("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
    ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
    ("pandas.core.indexes.range", "RangeIndex"), ("builtins", "slice"),
}


class _AllowList(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"class not allowed: {module}.{name}")
        if module == "numpy.core.multiarray":
            module = "numpy._core.multiarray"
        return super().find_class(module, name)


def hust_series(zip_path: Path, cell: str) -> list[float]:
    with zipfile.ZipFile(zip_path) as z:
        d = _AllowList(io.BytesIO(z.read(f"our_data/{cell}.pkl"))).load()
    if list(d.keys()) != [cell]:
        raise ValueError(f"{cell}: unexpected top-level keys {list(d.keys())}")
    dq = d[cell]["dq"]
    return [float(dq[k]) / 1000.0 for k in sorted(dq.keys())]


# ---- Tongji (per-cycle CSVs in the official zips) ----

def _tj_valid(q: list[float], partial: float = 0.5, jump: float = 0.05,
              prior: int = 5, keep_run: int = 3) -> list[bool]:
    """The authors' valid-cycle rule: a jump needs `keep_run` consecutive readings to be kept."""
    ok = [False] * len(q)
    hist: list[float] = []
    run: list[int] = []
    for i, v in enumerate(q):
        if v < partial:
            continue
        if not hist:
            ok[i] = True
            hist = [v]
            continue
        ref = float(np.median(hist[-prior:]))
        if abs(v - ref) <= jump:
            ok[i] = True
            hist.append(v)
            run = []
            continue
        run.append(i)
        if len(run) >= keep_run:
            for j in run:
                ok[j] = True
            hist.extend(q[j] for j in run)
            run = []
    return ok


def tongji_series(zip_path: Path, member: str, typ: str) -> list[float]:
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as f:
            rows = list(csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline="")))
    per: dict[int, float] = {}
    for r in rows[1:]:  # header: time/s, control/V/mA, Ecell/V, <I>/mA, Q discharge/mA.h, ...
        if not r or not r[8]:
            continue
        c = int(float(r[8]))
        per[c] = max(per.get(c, float("-inf")), float(r[4]))
    qd = [per[c] for c in sorted(per)]
    q = [v / TJ_NOMINAL_MAH[typ] for v in qd]
    return [v for v, ok in zip(q, _tj_valid(q)) if ok]


def tongji_member(cell: str, typ: str) -> str:
    condition, no = cell.split(" ", 1)[1].rsplit(" #", 1)
    idx = {"NCA": 1, "NCM": 2, "NCM+NCA": 3}[typ]
    return f"Dataset_{idx}_{typ.replace('+', '_')}_battery/{condition}-#{no}.csv"


# ---- windows, warnings, classes ----

def build_windows(units: list[tuple[str, list[float], int | None]]):
    """units in evaluation order -> (window ids, contexts, points per unit)."""
    ids: list[str] = []
    ctxs: list[np.ndarray] = []
    per_unit: list[tuple[str, list[int], int | None]] = []
    for unit, q, life in units:
        pts = warn_points(life)
        per_unit.append((unit, pts, life))
        for t in pts:
            ids.append(f"{unit}|{t}")
            ctxs.append(context(q, t))
    return ids, ctxs, per_unit


def raw_warnings(q_rows: np.ndarray, limit: float, min_head: bool, q50_col: int = 5) -> list[bool]:
    """q_rows: (n_windows, H or 1, n_levels) already rounded to 6 decimals, sorted per row."""
    q50 = q_rows[:, :, q50_col]
    if min_head:
        return [bool(v < limit) for v in q50[:, 0]]
    return [bool(np.any(row < limit)) for row in q50[:, :HORIZON]]


def classify_units(per_unit, warns: list[bool]) -> list[dict]:
    out = []
    k = 0
    for unit, pts, life in per_unit:
        w = warns[k:k + len(pts)]
        k += len(pts)
        if life is None:
            continue  # censored: no life, outside every share
        if not pts:
            out.append({"unit": unit, "life_k": life, "class": "missed", "t_issue": None, "lead": None})
            continue
        c = classify_early_warning(pts, w, life, persist=PERSIST, horizon=HORIZON, lead_min=LEAD_MIN)
        out.append({"unit": unit, "life_k": life, **c})
    return out


# ---- plain rivals, the same formulas as the authors' R reference ----

def ref_forecast(ctx: np.ndarray, method: str, horizon: int = HORIZON, w: int = 100) -> np.ndarray:
    """line / quad / last with prediction-interval quantiles at LEVELS[1:-1] (q10..q90)."""
    z = np.array([-1.2815515655446004, -0.8416212335729143, -0.5244005127080407,
                 -0.2533471031357997, 0.0, 0.2533471031357997, 0.5244005127080407,
                 0.8416212335729143, 1.2815515655446004])
    y = np.asarray(ctx[-w:], dtype=float)
    m = len(y)
    x = np.arange(1, m + 1, dtype=float)
    hh = np.arange(1, horizon + 1, dtype=float)
    if method == "line":
        X = np.column_stack([np.ones(m), x])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        s = np.sqrt(np.sum((y - X @ b) ** 2) / max(1, m - 2))
        x0 = m + hh
        mu = b[0] + b[1] * x0
        se = s * np.sqrt(1 + 1 / m + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    elif method == "quad":
        xs = x / m
        X = np.column_stack([np.ones(m), xs, xs ** 2])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        s = np.sqrt(np.sum((y - X @ b) ** 2) / max(1, m - 3))
        x0 = (m + hh) / m
        X0 = np.column_stack([np.ones(horizon), x0, x0 ** 2])
        mu = X0 @ b
        se = s * np.sqrt(1 + np.einsum("ij,jk,ik->i", X0, np.linalg.inv(X.T @ X), X0))
    elif method == "last":
        d = np.diff(y)
        s = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
        mu = np.repeat(y[-1], horizon)
        se = s * np.sqrt(hh)
    else:
        raise ValueError(method)
    qs = mu[:, None] + se[:, None] * z[None, :]
    return np.round(qs, 6)