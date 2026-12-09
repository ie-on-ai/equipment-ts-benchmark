# Walkthrough: how the two tasks are scored

This document explains the protocol well enough to re-derive every table by hand.
Numbers quoted here come from the committed `results/` and `reference/` tables.

## 1. The battery early-warning protocol

**Unit.** One cell. Its series is the per-cycle discharge capacity in order (MATR and
HUST in Ah, Tongji as a fraction of nominal). MATR cells resumed in a later batch are
joined by barcode; the source's all-zero placeholder row (missing cycle 1) is dropped.
Tongji cycles pass a valid-cycle rule: a reading below half nominal is dropped, and a
jump beyond 0.05 of nominal from the median of the last five kept readings is kept only
once three consecutive readings confirm it.

**End of life (`life_k`).** The first cycle below the limit (0.88 Ah MATR/HUST, 0.80 of
nominal Tongji). If no recorded cycle is below it but the last is below 0.89 Ah
(MATR/HUST), the test stopped at the limit: life is the cycle after the last recorded
one. Otherwise the cell is censored and outside every share.

**Evaluation points.** Every 10 cycles from cycle 100, strictly before `life_k`. At each
point the forecaster sees at most the last 1,024 cycles, rounded to 6 decimals exactly
as the authors' runner wrote them.

**Warning.** Path head: the median quantile path dips below the limit anywhere in the
next 100 cycles. Min head: the model's direct forecast of the horizon minimum, its
median below the limit (one row per window). A warning is *issued* once raised at two
consecutive points; notice = `life_k` − issue point. Classes: early > 100, in time
20–100, late 1–19, missed never. Quantiles are sorted per row and rounded to 6 decimals
before the comparison, mirroring the reference runner.

**Splits.** `manifests/splits/` holds the authors' seeded draws of 2026-11-28, made
before any held-back outcome was read; row order is the batching order. Held: MATR 68,
HUST 50, Tongji 69. Scored: 65 / 50 / 54.

**Models.** Chronos-3 tiny/small/base with `cross_learning=False` (batch 128), small and
base also with `aggregation="min"`, and Timestral-209M in equal-length batches of 128
(patch-padded with masked zeros inside the library). Plain rivals line/quad/last are
computed here with least squares and prediction-interval quantiles; quad runs on HUST
and Tongji only, as in the reference evaluation, so the pooled table holds 12 methods.
Chronos-2, TimesFM 2.5, TiRex-2 and Toto 2.0 classes come from
`reference/battery-baselines.csv`.

**Verdicts** (rules fixed before testing; deltas from integer counts, rounded to 3
decimals for display):

| H | Rule | Result |
|---|---|---|
| H1 | tiny − Chronos-2 in-time share, MATR: supported ≥ 0, rejected ≤ −0.10 | +0.169, supported |
| H2 | base early share, MATR: supported ≤ 0.10, rejected ≥ 0.20 | 0.169, cannot tell |
| H3 | base vs Chronos-2 on HUST and Tongji: shares ≥ −0.04 both, paired median notice ≥ 0 both and ≥ +10 on one; rejected if either share < −0.04 or both medians ≤ 0 | Tongji −0.204, medians 0 / −15: rejected |
| H4 | min-head vs path on MATR: in-time ≥ −0.05 and early ≤ 0; rejected if in-time < −0.05 or early > +0.05 | +0.138 / −0.062, supported |
| H5 | base − Timestral pooled in-time: supported ≥ −0.02, rejected ≤ −0.05 | −0.065, rejected |

Paired notice uses only cells where both methods warned in time or late.

## 2. The SMARTEOLE covariate protocol

**Origins.** Every 1,440 minutes per turbine, a 2,048-minute context plus a 60-minute
horizon, kept only where target and all five covariates are finite: 269 known-half and
233 held-half origins. The split is temporal at 2020-04-06 00:00 UTC; the held half was
opened only after the authors' pre-registered checkpoint (provenance:
`reference/README.md`; no Git history ships with this repository).

**Covariates.** Wind speed, blade-1 pitch angle, generator speed, temperature, nacelle
position — contemporaneous turbine states, z-scored on the context only. This tests
digital-twin/residual mapping, not advance weather forecasting.

**Scoring.** Per origin: MAE of the median path, peak absolute error of the horizon
maximum, 80%/98% coverage, mean 80% width, share above q90/q99. The max head scores the
horizon peak against its single quantile row (no path MAE).

**Rivals.** Persistence (last value, spread from the last 512 changes), ridge on
z-scored covariates (c512 and c2048), and a cubic ridge (z, z², z³; λ=10) — the plain
nonlinear rival of the same shape. The cubic's unclipped extrapolation blows up on five
held origins (out-of-range covariates); the robust table sets those apart.

**Configurations.** Chronos-3 small univariate c512, small pf c512/c2048, base pf c2048,
base pf c2048 with `aggregation="max"`; Timestral univariate c512 and pf c2048.
`cross_learning=False`, batch 64 (Chronos-3) / 32 (Timestral), CPU, 8 threads, seed 0.

**Precision is part of the protocol.** Origin windows are stored as float32; z-scoring
keeps float32 (the mean and spread are computed as Python floats); the intercept column
of ones upcasts each ridge design matrix to float64 while the target stays float32;
Chronos-3 and Timestral inputs are cast to float32 at the model boundary. These choices
move the cubic rival's blow-up-dominated mean by a few thousandths of a kW and the
c512 peak by hundredths, so they are mirrored exactly rather than "cleaned up".

## 3. What the read-only reviews caught

The reviews were done by fresh AI coding-agent sessions that were given the case, not its
conclusions, and edited nothing. They were not human reviewers.

- Deciding deltas had been computed from rounded shares; fixed to integer counts (three
  numbers moved by 0.001, no verdict changed).
- `aggregation` silently switches other inference settings: H4 is a configuration
  comparison, worded as such everywhere.
- The pooled battery table drops quad (no MATR score); tiny is first pooled but not
  per-lab first; inverse scaling holds for path models on MATR/Tongji/pooled only.
- H5's pooled rejection is Tongji-driven; base wins MATR.
- Timestral batches are patch-padded with masked zeros, not unpadded.
- SMARTEOLE: the cubic rival's mean is an extrapolation artifact; longer context hurt
  small on the blind half; the max head over-covers (0.884); Timestral is 2.3× faster.

## 4. Reproduction checks

`eqbench run --task battery --all --verify <reference classes>` compares every cell
class (new models and plain rivals) against a full reference evaluation: 0 differences
expected. The SMARTEOLE summary's metric columns reproduce the reference summary;
timings do not (machine-dependent). Unit tests cover the license gate, the
`cross_learning=False` guard, protocol edges, the valid-cycle rule and the manifests.

Measured on this repository's first full run (2026-12-07, same Mac as the reference):
every foundation-model and plain-rival per-origin metric matches the reference within
0.000244 (six-decimal write rounding), except the cubic rival's five blow-up origins
(below). The cubic rival matches on all 228 clean origins
(`reference/smarteole-held-clean228.csv`: clean mean 40.657 kW both) and on the identity
of its five blow-up origins; on those five, unclipped cubic extrapolation amplifies
BLAS/numpy-build differences to at most 1.22 kW of per-origin MAE (~3e-5 relative),
moving the blow-up-dominated mean by 0.010 kW (25664.045 here against 25664.055 in the
reference). That mean is therefore environment-sensitive at the third decimal and is
not a reproduction target; the clean-228 table is.