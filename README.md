# equipment-ts-benchmark

Reproducible, leakage-guarded benchmark of open-weight time-series foundation models on
open-licensed industrial equipment data. Two tasks, one command each:

- **Battery early warning (frozen protocol).** 169 scored lithium-ion cells (187 held
  back: MATR 65 of 68, HUST 50 of 50, Tongji/KIT 54 of 69) from three public datasets:
  does a zero-shot forecast of a cell's own capacity history warn 20–100 cycles before
  end of life, under an operating point fixed before any model was scored? Chronos-3
  tiny/small/base (path head; small and base also with the native horizon-minimum head)
  and Mistral Timestral-209M are forecast here; Chronos-2, TimesFM 2.5, TiRex-2, Toto 2.0
  and three plain rivals accompany them as reference baselines on the identical splits.
  Those reference baselines and the split draws come from the authors' earlier evaluation in a
  private workbench and are not re-run here (see `reference/README.md`).
- **SMARTEOLE covariate forecasting (blind held half).** Seven wind turbines, 1-minute
  SCADA: 60-minute active-power forecasts with five companion covariates, long context,
  tail calibration and a native horizon-maximum head, against persistence, linear and
  cubic ridge rivals.

Everything runs on CPU with pinned checkpoints, pinned dependencies (`uv.lock`),
pre-registered splits and `cross_learning=False` on every Chronos-3 call.

## Headline results

All numbers below come from a single reference run on one machine (CPU); timings are
machine-dependent.

Battery (in-time warning share; `results/battery-summary-pooled.csv`,
`results/battery-verdicts.csv`):

| Finding | Number |
|---|---|
| Chronos-3 **tiny (25M)** is first pooled over the 169 cells | 156/169 = 0.923 in time, 0.030 early |
| …but not first per lab: HUST's straight line is 50/50; Tongji's Chronos-2, small-min and Timestral 47/54 | 0.870 vs tiny 0.852 |
| Among path models, in-time share **falls as size grows** on MATR, Tongji and pooled (not HUST) | 0.938 > 0.862 > 0.738 (MATR) |
| The native **min-head configuration** rescues the larger checkpoints | base MATR +0.138 in time, −0.062 early; small Tongji 0.704 → 0.870 |
| Pooled, **Timestral beats Chronos-3 base**; the loss is Tongji-driven, base wins MATR | 0.846 vs 0.781 (−0.065); MATR 0.723 vs 0.738 |
| Base's MATR early-warning share lands between the pre-registered lines | 0.169 (cannot tell) |

The min-head gain is a **configuration comparison**, not an isolated aggregation effect:
setting `aggregation` in Chronos-3 also disables symmetric averaging, trend differencing
and context upsampling. Read every pooled number beside its per-lab numbers.

SMARTEOLE (60-min MAE, kW; `results/smarteole-held-summary.csv`,
`reference/smarteole-held-clean228.csv`):

| Finding | Number |
|---|---|
| Chronos-3 base with covariates vs linear ridge | 22.29 vs 89.45 kW |
| …vs the cubic ridge rival, after its 5 extrapolation blow-ups are set apart | 21.09 vs 40.66 kW mean on 228 clean origins (+48.1%); medians over all 233 origins: 8.95 vs 23.64 |
| Longer context **hurt** Chronos-3 small on the blind half | c2048 26.13 vs c512 23.51 kW |
| Apache-2.0 base beats Modified-MIT Timestral on 6 of 7 turbines | 22.29 vs 23.85 kW; Timestral ≈2.3× faster on CPU (reference run; machine-dependent) |
| 80% interval coverage, path head | 0.828 (width 75.8 kW) |
| Native max head cuts peak MAE at half the compute, but over-covers | 34.95 → 29.78 kW; coverage 0.884 |

## Model licenses

| Model | Checkpoint | License | Runs under |
|---|---|---|---|
| Chronos-3 tiny / small / base | `amazon/chronos-3-{tiny,small,base}` | Apache-2.0 | `--apache-only` (default) and `--all` |
| Chronos-2 (reference baselines only) | `amazon/chronos-2` | Apache-2.0 | not re-run here |
| Timestral-209M | `mistralai/Timestral-209M` ([LICENSE](https://huggingface.co/mistralai/Timestral-209M/blob/main/LICENSE)) | Modified MIT: if your company's (or employer's) global consolidated monthly revenue exceeded USD 20M in the preceding month, this licence grants no rights; such companies may request a commercial licence from Mistral AI or use Mistral AI's hosted services | `--all` only |

`--apache-only` never downloads or loads Timestral weights. Exact Hugging Face revision
SHAs are in `manifests/models.json`.

## Data attribution

No raw data is committed; `manifests/datasets.json` lists each source with its licence and
checksums. The derived numbers in `results/` and `reference/` contain information from:

- MATR: Severson et al. (2019), *Nature Energy* 4, 383–391. CC BY 4.0.
- HUST: Ma et al. (2022), *Energy & Environmental Science* 15(10), 4083–4094,
  https://doi.org/10.1039/d2ee01676a. CC BY 4.0.
- Tongji: Zhu et al. (2022), *Nature Communications* 13, 2261,
  https://doi.org/10.5281/zenodo.6405084. CC BY 4.0.
- SMARTEOLE: Simley et al. (2022), Zenodo, https://doi.org/10.5281/zenodo.7342466.
  Licence Ouverte / Open Licence 2.0 (Etalab). Acknowledgement requested by the data providers:
  "The dataset used in this research has been obtained by ENGIE Green in the scope of French
  national project SMARTEOLE (grant no. ANR-14-CE05-0034)."

Measured values are not redistributed: `results/smarteole-held.csv` carries forecast errors per
origin, not the measured power, and the battery tables carry each cell's scored warning class,
warning cycle and lead, computed from the downloaded data.

## Reproduce

```sh
uv sync --extra chronos3 --extra timestral     # or --extra all-models
uv run eqbench fetch smarteole-wind-farm-control   # downloads + SHA-256 verifies
uv run eqbench run --task smarteole --all          # blind held half, ~30 min CPU
uv run eqbench run --task battery --all            # 169 cells, ~1 h CPU
```

The battery raw files (MATR `.mat` batches, HUST `our_data.zip`, Tongji zips) are large
and two hosts require a browser session: `eqbench fetch` verifies SHA-256 checksums of
files you place in the cache (`~/.cache/eqbench/datasets`, or `EQBENCH_DATA_DIR`), and
prints the official source page for any file it cannot download itself
(`manifests/datasets.json`). Tongji and SMARTEOLE download automatically.

Tables land in `results/`; `--verify <classes.csv>` compares every computed cell class
against a reference evaluation when you have one. `uv run --extra dev pytest` runs the
unit tests (leakage guards, license gate, protocol edges, split manifests).

## Data

| Dataset | License | Citation |
|---|---|---|
| MATR fast-charge cells | CC BY 4.0 | Severson et al. (2019), Nature Energy 4, 383–391 |
| HUST LFP cells | CC BY 4.0 | Ma et al. (2022), Energy & Environmental Science |
| Tongji/KIT 18650 cells | CC BY 4.0 | Zhu et al. (2022), Nature Communications 13, 2261 |
| SMARTEOLE wind farm control | Etalab 2.0 | Simley et al. (2022), Zenodo doi:10.5281/zenodo.7342466 |

Raw data is never committed. `manifests/datasets.json` carries official URLs, licenses,
citations and SHA-256 checksums; `manifests/splits/` carries the pre-registered held-back
manifests (public identifiers only) and their draw rules.

## Limits, stated plainly

- The battery task is a **post-hoc model-version replication**: the held-back outcomes
  were read by the authors on 2026-11-28 before these model versions existed. No
  threshold, window or split was changed for it; the blind companion is SMARTEOLE.
- Whether any model saw these public cells in training is not knowable from the data.
- Censored cells (stopped before end of life) are outside every share: MATR 3, Tongji 15;
  5 Tongji cells are too short to reach two evaluation points and count as missed for
  every method.
- `secs_per_origin` is machine- and load-dependent; it is reported, not reproduced.
- The cubic ridge rival's mean MAE is dominated by five unclipped extrapolation
  blow-ups; always read `reference/smarteole-held-robust.csv` beside it. The blow-up
  mean is environment-sensitive at the third decimal (BLAS-build noise amplified by
  extrapolation); the clean-228 comparison reproduces exactly.

## Contributing and authorship

See `CONTRIBUTING.md` for the benchmark rules (open licenses only, pre-registered splits,
plain rivals, explicit license gates) and the authorship/tooling note. Benchmark code is
MIT-licensed (`LICENSE`); dataset and model weights keep their own licenses above.