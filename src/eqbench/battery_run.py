"""Run the frozen-protocol battery benchmark and decide H1-H5 by the pre-registered rules.

New models (Chronos-3 tiny/small/base, their min-head configurations, Timestral-209M)
are forecast here; the plain rivals line/quad/last are computed here with the authors'
formulas; the older foundation-model baselines (Chronos-2, TimesFM 2.5, TiRex-2,
Toto 2.0) are read from reference/battery-baselines.csv, the authors' frozen-protocol
evaluation on the same public splits (see reference/README.md).
"""

from __future__ import annotations

import csv
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

from eqbench import battery as B
from eqbench import splits
from eqbench.models import forecast_chronos3, forecast_timestral

ROOT = Path(__file__).resolve().parents[2]
NEW_MODELS = ("chronos3-tiny", "chronos3-small", "chronos3-base",
              "chronos3-small-min", "chronos3-base-min", "timestral")
BASELINE_MODELS = ("chronos2", "timesfm25", "tirex2", "toto2-22m", "line", "quad", "last")


def _round_rows(a: np.ndarray) -> np.ndarray:
    return np.asarray([[B._r6(v) for v in row] for row in a.reshape(-1, a.shape[-1])]).reshape(a.shape)


def load_units(data_dir: Path, lab: str) -> list[tuple[str, list[float], int | None]]:
    """Held units in evaluation order, with series and life; censored units keep life None."""
    if lab == "MATR":
        rows = splits.load_held("matr")
        census = {}
        paths = {}
        for batch in B.MATR_BATCHES:
            p = data_dir / "matr-fast-charge-cells" / f"{batch}_batchdata_updated_struct_errorcorrect.mat"
            paths[batch] = p
            for c in B.matr_census(p):
                census.setdefault(c["barcode"], []).append((batch, c["index"], p))
        for bc in census:
            census[bc].sort(key=lambda t: B.MATR_BATCHES.index(t[0]))
        splits.check_manifest("matr", set(census))
        units = []
        for r in rows:
            parts = census[r["barcode"]]
            q = B.matr_series(parts)
            units.append((r["barcode"], q, B.life_from_q(q, B.MATR_EOL_AH, B.MATR_STOP_AH)))
        return units
    if lab == "HUST":
        zp = data_dir / "hust-lfp-cells" / "our_data.zip"
        with zipfile.ZipFile(zp) as z:
            available = {n[len("our_data/"):-len(".pkl")] for n in z.namelist()
                         if n.startswith("our_data/") and n.endswith(".pkl")}
        rows = splits.check_manifest("hust", available)
        units = []
        for r in rows:
            q = B.hust_series(zp, r["cell"])
            units.append((r["cell"], q, B.life_from_q(q, B.MATR_EOL_AH, B.MATR_STOP_AH)))
        return units
    rows = splits.load_held("tongji")
    units = []
    for r in rows:
        zp = data_dir / "tongji-ncm-nca-cells" / B.TJ_ZIP[r["type"]]
        member = B.tongji_member(r["cell"], r["type"])
        with zipfile.ZipFile(zp) as z:
            if member not in z.namelist():
                raise ValueError(f"tongji: manifest member absent from zip: {member}")
        q = B.tongji_series(zp, member, r["type"])
        units.append((r["cell"], q, B.life_from_q(q, B.TJ_EOL_FRAC, None)))
    return units


def load_reference() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    with open(ROOT / "reference" / "battery-baselines.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault((r["lab"], r["method"]), []).append(
                {"unit": r["unit"], "life_k": int(r["life_k"]), "class": r["class"],
                 "t_issue": int(r["t_issue"]) if r["t_issue"] else None,
                 "lead": int(r["lead"]) if r["lead"] else None})
    return out


def decide_verdicts(h1, h2, h3h, h3t, h3lh, h3lt, h4i, h4e, h5) -> dict[str, str]:
    """The pre-registered H1-H5 decision rules, on integer-count deltas."""
    return {
        "H1": "supported" if h1 >= 0.00 else "rejected" if h1 <= -0.10 else "cannot_tell",
        "H2": "supported" if h2 <= 0.10 else "rejected" if h2 >= 0.20 else "cannot_tell",
        "H3": ("supported" if h3h >= -0.04 and h3t >= -0.04 and h3lh >= 0 and h3lt >= 0 and max(h3lh, h3lt) >= 10
               else "rejected" if h3h < -0.04 or h3t < -0.04 or (h3lh <= 0 and h3lt <= 0) else "cannot_tell"),
        "H4": "supported" if h4i >= -0.05 and h4e <= 0 else "rejected" if h4i < -0.05 or h4e > 0.05 else "cannot_tell",
        "H5": ("supported" if h5 >= -0.02 else "rejected" if h5 <= -0.05 else "cannot_tell") if h5 is not None else "cannot_tell",
    }


def run(data_dir: Path, out_dir: Path, apache_only: bool = True, log=print) -> dict[str, Path]:
    np.random.seed(0)
    ref = load_reference()
    classes: list[dict] = []
    for lab, limit in (("MATR", B.MATR_EOL_AH), ("HUST", B.MATR_EOL_AH), ("Tongji", B.TJ_EOL_FRAC)):
        units = load_units(data_dir, lab)
        scored = [(u, q, l) for u, q, l in units if l is not None]
        log(f"{lab}: {len(units)} held, {len(scored)} scored, {len(units) - len(scored)} censored")
        ids, ctxs, per_unit = B.build_windows(scored)
        for m in NEW_MODELS:
            if m == "timestral":
                if apache_only:
                    continue
                q = forecast_timestral(ctxs, B.HORIZON, levels=B.LEVELS, apache_only=False,
                                       batch_size=B.BATCH_SIZE)
                q = _round_rows(np.sort(q, axis=-1))
                warns = B.raw_warnings(q, limit, min_head=False)
            else:
                base = m[:-4] if m.endswith("-min") else m
                agg = "min" if m.endswith("-min") else None
                q = forecast_chronos3(base, ctxs, B.HORIZON, levels=B.LEVELS,
                                      aggregation=agg, apache_only=apache_only, batch_size=B.BATCH_SIZE)
                if agg is not None:
                    q = q[:, None, :]  # one horizon-minimum row per window
                q = _round_rows(q)
                warns = B.raw_warnings(q, limit, min_head=agg is not None)
            for c in B.classify_units(per_unit, warns):
                classes.append({"lab": lab, "method": m, **c})
            log(f"{lab} {m}: {sum(c['class'] == 'in time' for c in classes if c['lab'] == lab and c['method'] == m)} in time")
        # plain rivals, computed here (quad on HUST and Tongji only, as in the closed cases)
        for m in ("line", "quad", "last"):
            if m == "quad" and lab == "MATR":
                continue
            warns = []
            for ctx in ctxs:
                q = B.ref_forecast(ctx, m)
                warns.append(bool(np.any(q[:, 4] < limit)))
            for c in B.classify_units(per_unit, warns):
                classes.append({"lab": lab, "method": m, **c})
        for m in ("chronos2", "timesfm25", "tirex2", "toto2-22m"):
            for c in ref[(lab, m)]:
                classes.append({"lab": lab, "method": m, **c})
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    with open(out_dir / "battery-classes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=["lab", "method", "unit", "life_k", "class", "t_issue", "lead"])
        w.writeheader()
        w.writerows(classes)
    paths["classes"] = out_dir / "battery-classes.csv"

    summ = []
    for lab in ("MATR", "HUST", "Tongji"):
        for m in sorted({c["method"] for c in classes if c["lab"] == lab}):
            rows = [c for c in classes if c["lab"] == lab and c["method"] == m]
            leads = [c["lead"] for c in rows if c["lead"] is not None]
            summ.append({"lab": lab, "method": m, "units": len(rows),
                         "in_time": sum(c["class"] == "in time" for c in rows),
                         "early": sum(c["class"] == "early" for c in rows),
                         "late": sum(c["class"] == "late" for c in rows),
                         "missed": sum(c["class"] == "missed" for c in rows),
                         "share_in_time": round(sum(c["class"] == "in time" for c in rows) / len(rows), 3),
                         "share_early": round(sum(c["class"] == "early" for c in rows) / len(rows), 3),
                         "lead_median": float(np.median(leads)) if leads else ""})
    with open(out_dir / "battery-summary-by-lab.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    paths["by_lab"] = out_dir / "battery-summary-by-lab.csv"

    pooled = []
    for m in sorted({c["method"] for c in classes}):
        labs = {c["lab"] for c in classes if c["method"] == m}
        if len(labs) != 3:
            continue
        rows = [c for c in classes if c["method"] == m]
        leads = [c["lead"] for c in rows if c["lead"] is not None]
        pooled.append({"method": m, "labs": 3, "units": len(rows),
                       "in_time": sum(c["class"] == "in time" for c in rows),
                       "early": sum(c["class"] == "early" for c in rows),
                       "late": sum(c["class"] == "late" for c in rows),
                       "missed": sum(c["class"] == "missed" for c in rows),
                       "share_in_time": round(sum(c["class"] == "in time" for c in rows) / len(rows), 3),
                       "share_early": round(sum(c["class"] == "early" for c in rows) / len(rows), 3),
                       "lead_median": float(np.median(leads)) if leads else ""})
    pooled.sort(key=lambda r: (-r["share_in_time"], r["method"]))
    with open(out_dir / "battery-summary-pooled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(pooled[0]))
        w.writeheader()
        w.writerows(pooled)
    paths["pooled"] = out_dir / "battery-summary-pooled.csv"

    def get(lab, m, col):
        return next(r[col] for r in summ if r["lab"] == lab and r["method"] == m)

    def paired(lab, m, refm):
        a = {c["unit"]: c for c in classes if c["lab"] == lab and c["method"] == m}
        b = {c["unit"]: c for c in classes if c["lab"] == lab and c["method"] == refm}
        ds = []
        for u, ca in a.items():
            cb = b.get(u)
            if cb and ca["class"] in ("in time", "late") and cb["class"] in ("in time", "late"):
                ds.append(ca["lead"] - cb["lead"])
        ds.sort()
        q = lambda p: float(np.quantile(ds, p)) if ds else ""
        return {"lab": lab, "method": m, "ref": refm, "units_both": len(ds),
                "lead_delta_median": float(np.median(ds)) if ds else "",
                "lead_delta_q25": q(0.25), "lead_delta_q75": q(0.75),
                "more_notice": sum(d > 0 for d in ds), "less_notice": sum(d < 0 for d in ds)}

    pair = [paired(lab, m, r) for lab in ("MATR", "HUST", "Tongji")
            for m in NEW_MODELS if not (m == "timestral" and apache_only)
            for r in ("chronos2", "line")]
    with open(out_dir / "battery-paired-notice.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(pair[0]))
        w.writeheader()
        w.writerows(pair)
    paths["paired"] = out_dir / "battery-paired-notice.csv"

    def gp(lab, m, r, col):
        return next(x[col] for x in pair if x["lab"] == lab and x["method"] == m and x["ref"] == r)

    n_matr, n_hust, n_tj = get("MATR", "chronos2", "units"), get("HUST", "chronos2", "units"), get("Tongji", "chronos2", "units")
    n_all = n_matr + n_hust + n_tj
    d = lambda a, b, n: round((a - b) / n, 3)
    h1 = d(get("MATR", "chronos3-tiny", "in_time"), get("MATR", "chronos2", "in_time"), n_matr)
    h2 = round(get("MATR", "chronos3-base", "early") / n_matr, 3)
    h3h = d(get("HUST", "chronos3-base", "in_time"), get("HUST", "chronos2", "in_time"), n_hust)
    h3t = d(get("Tongji", "chronos3-base", "in_time"), get("Tongji", "chronos2", "in_time"), n_tj)
    h3lh, h3lt = gp("HUST", "chronos3-base", "chronos2", "lead_delta_median"), gp("Tongji", "chronos3-base", "chronos2", "lead_delta_median")
    h4i = d(get("MATR", "chronos3-base-min", "in_time"), get("MATR", "chronos3-base", "in_time"), n_matr)
    h4e = d(get("MATR", "chronos3-base-min", "early"), get("MATR", "chronos3-base", "early"), n_matr)
    pb = next(r for r in pooled if r["method"] == "chronos3-base")
    pt = next((r for r in pooled if r["method"] == "timestral"), None)
    h5 = d(pb["in_time"], pt["in_time"], n_all) if pt else None
    v = decide_verdicts(h1, h2, h3h, h3t, h3lh, h3lt, h4i, h4e, h5)
    v1, v2, v3, v4, v5 = v["H1"], v["H2"], v["H3"], v["H4"], v["H5"]
    dec = {"h1_tiny_minus_c2_matr": h1, "h2_c3base_early_matr": h2, "h3_hust_share_delta": h3h,
           "h3_tj_share_delta": h3t, "h3_hust_lead_delta": h3lh, "h3_tj_lead_delta": h3lt,
           "h4_min_minus_path_in_time_matr": h4i, "h4_min_minus_path_early_matr": h4e,
           "h5_c3base_minus_timestral_pooled": h5}
    with open(out_dir / "battery-deciding.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(dec))
        w.writeheader()
        w.writerow(dec)
    paths["deciding"] = out_dir / "battery-deciding.csv"
    verdicts = [
        {"hypothesis": "H1", "verdict": v1, "deciding_number": h1,
         "deciding_text": f"MATR share_in_time: chronos3-tiny {get('MATR', 'chronos3-tiny', 'share_in_time'):.3f} ({get('MATR', 'chronos3-tiny', 'in_time')}/{n_matr}) vs chronos2 {get('MATR', 'chronos2', 'share_in_time'):.3f} ({get('MATR', 'chronos2', 'in_time')}/{n_matr}), delta {h1:+.3f} (supported >= 0.00, rejected <= -0.10)"},
        {"hypothesis": "H2", "verdict": v2, "deciding_number": h2,
         "deciding_text": f"MATR share_early: chronos3-base {h2:.3f} ({get('MATR', 'chronos3-base', 'early')}/{n_matr}) vs chronos2 {get('MATR', 'chronos2', 'share_early'):.3f} ({get('MATR', 'chronos2', 'early')}/{n_matr}) (supported <= 0.10, rejected >= 0.20)"},
        {"hypothesis": "H3", "verdict": v3, "deciding_number": max(h3lh, h3lt),
         "deciding_text": f"HUST share delta {h3h:+.3f}, paired median lead delta {h3lh:+.1f}; Tongji share delta {h3t:+.3f}, paired median lead delta {h3lt:+.1f}"},
        {"hypothesis": "H4", "verdict": v4, "deciding_number": h4i,
         "deciding_text": f"MATR chronos3-base-min vs chronos3-base: share_in_time delta {h4i:+.3f}, share_early delta {h4e:+.3f}"},
        {"hypothesis": "H5", "verdict": v5, "deciding_number": h5,
         "deciding_text": (f"Pooled {n_all} cells share_in_time: chronos3-base {pb['share_in_time']:.3f} ({pb['in_time']}/{n_all}) vs timestral {pt['share_in_time']:.3f} ({pt['in_time']}/{n_all}), delta {h5:+.3f} (MATR {get('MATR', 'chronos3-base', 'share_in_time'):.3f} vs {get('MATR', 'timestral', 'share_in_time'):.3f}; HUST {get('HUST', 'chronos3-base', 'share_in_time'):.3f} vs {get('HUST', 'timestral', 'share_in_time'):.3f}; Tongji {get('Tongji', 'chronos3-base', 'share_in_time'):.3f} vs {get('Tongji', 'timestral', 'share_in_time'):.3f})"
                          if pt else "timestral not run under --apache-only; H5 cannot be decided without it")},
    ]
    with open(out_dir / "battery-verdicts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(verdicts[0]))
        w.writeheader()
        w.writerows(verdicts)
    paths["verdicts"] = out_dir / "battery-verdicts.csv"
    for v in verdicts:
        log(f"{v['hypothesis']} {v['verdict']} ({v['deciding_number']:+.3f})")
    return paths