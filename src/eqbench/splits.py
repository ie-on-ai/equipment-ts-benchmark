"""Pre-registered held-back splits for the battery benchmark.

The manifests under manifests/splits/ are the authors' draws of 2026-11-28, made in
their R workbench before any held-back outcome was read (MATR: units sorted by barcode
within starting batch, seeded halves with seed 20261128 + batch number; HUST: seeded
thirds per protocol group, seed 20261128 + group; Tongji: seeded halves per stratum,
seed 20261128 + stratum number). The draws are committed as manifests so reproduction
does not depend on re-deriving another language's RNG. Row order is the evaluation
order (the order walk-forward windows are batched), which is part of the protocol.

A held unit whose test stopped before end of life (censored) carries no life and is
excluded from scoring, reported apart: MATR 68 held / 65 scored, HUST 50 / 50,
Tongji 69 held / 54 scored, of which 5 are too short to reach two evaluation points.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "manifests" / "splits"


def load_held(dataset: str) -> list[dict[str, str]]:
    fn = {"matr": "matr-held.csv", "hust": "hust-held.csv", "tongji": "tongji-held.csv"}[dataset]
    with open(SPLITS / fn, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_manifest(dataset: str, available: set[str]) -> list[dict[str, str]]:
    """Every manifest unit must exist in the loaded census; return the manifest rows."""
    rows = load_held(dataset)
    missing = [r for r in rows if r[{"matr": "barcode", "hust": "cell", "tongji": "cell"}[dataset]] not in available]
    if missing:
        raise ValueError(f"{dataset}: manifest units absent from the data: {missing[:5]}")
    return rows