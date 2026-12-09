"""Deterministic early-warning and probabilistic forecast scoring metrics."""

from __future__ import annotations

import numpy as np


def classify_early_warning(
    eval_points: list[int],
    raw_warnings: list[bool],
    life_k: int,
    persist: int = 2,
    horizon: int = 100,
    lead_min: int = 20,
) -> dict[str, int | str | None]:
    """Classify one unit's walk-forward warning stream.

    A warning is issued at the first evaluation point where `persist` consecutive raw warnings occur.
    - early: lead > horizon
    - in time: lead_min <= lead <= horizon
    - late: lead < lead_min
    - missed: never issued
    """
    if len(eval_points) != len(raw_warnings):
        raise ValueError("eval_points and raw_warnings must have equal length")
    run = 0
    t_issue: int | None = None
    for t, w in zip(eval_points, raw_warnings):
        run = run + 1 if bool(w) else 0
        if run >= persist:
            t_issue = int(t)
            break
    if t_issue is None:
        return {"class": "missed", "t_issue": None, "lead": None}
    lead = int(life_k - t_issue)
    if lead > horizon:
        cls = "early"
    elif lead >= lead_min:
        cls = "in time"
    else:
        cls = "late"
    return {"class": cls, "t_issue": t_issue, "lead": lead}


def score_max_head(peak_true: float, q_row: np.ndarray) -> dict[str, float]:
    """Score a direct horizon-maximum head: one quantile row for the horizon peak."""
    q01, q10, q50, q90, q99 = (float(v) for v in q_row)
    return {
        "mae": float("nan"),
        "peak_ae": abs(q50 - peak_true),
        "cov80": float(q10 <= peak_true <= q90),
        "cov98": float(q01 <= peak_true <= q99),
        "width80": q90 - q10,
        "above_q90": float(peak_true > q90),
        "above_q99": float(peak_true > q99),
    }


def score_probabilistic_horizon(y_true: np.ndarray, q_pred: np.ndarray) -> dict[str, float]:
    """Score one horizon [H] against quantile predictions [H, 5] at levels (0.01, 0.1, 0.5, 0.9, 0.99)."""
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(q_pred, dtype=float)
    if q.shape != (len(y), 5):
        raise ValueError(f"Expected q_pred shape {(len(y), 5)}, got {q.shape}")
    q01, q10, q50, q90, q99 = q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4]
    return {
        "mae": float(np.mean(np.abs(q50 - y))),
        "peak_ae": float(abs(float(np.max(q50)) - float(np.max(y)))),
        "cov80": float(np.mean((y >= q10) & (y <= q90))),
        "cov98": float(np.mean((y >= q01) & (y <= q99))),
        "width80": float(np.mean(q90 - q10)),
        "above_q90": float(np.mean(y > q90)),
        "above_q99": float(np.mean(y > q99)),
    }
