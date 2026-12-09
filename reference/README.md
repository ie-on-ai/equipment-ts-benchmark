# Reference baseline results

`battery-baselines.csv` holds the authors' frozen-protocol evaluation of the seven
baseline methods (Chronos-2, TimesFM 2.5, TiRex-2, Toto 2.0, straight line, quadratic,
last value) on exactly the held-back splits in `manifests/splits/`, under the operating
point documented in `src/eqbench/battery.py` (evaluation points every 10 cycles from
cycle 100, context <= 1024, horizon 100, persist 2, notice >= 20).

Provenance: computed 2026-11-28 in the authors' private R workbench on the same public
raw files, and re-verified cell-by-cell on 2026-12-07 by a separate read-only review (a fresh AI
coding-agent session given the case, not a human reviewer) of the replication case (1,118 rows, zero mismatches against the raw warning flags and
the recomputed end-of-life of every cell). The workbench itself is not public; these
numbers are the authors' own results on public data and are released with this repository.

The runner recomputes the three plain rivals (line, quad, last) itself and checks them
against this table; the four older foundation models are not re-run here (their
checkpoints and adapters are outside this repository's scope), so their classes are
read from this table. `eqbench run --task battery --verify <closed classes csv>`
additionally compares every newly computed cell class against a full reference
evaluation when one is available locally.
## SMARTEOLE reference tables

`smarteole-held-summary.csv` is the authors' blind held-half evaluation of 2026-12-07
(233 origins, seven turbines). `smarteole-held-robust.csv` reports robust statistics
(median, p95, max) over **all 233 held origins**; the cubic rival's mean there remains
blow-up-dominated. `smarteole-held-clean228.csv` sets the cubic's five blow-up origins
apart (228 origins per model): means and medians on the clean set.
`smarteole-held-by-turbine.csv` holds the per-turbine breakdowns.
`smarteole-known-summary.csv` is the known-half rehearsal (269 origins, ten
configurations; the cubic rival entered the runner after the rehearsal, so it is absent
there).
`eqbench run --task smarteole --all` regenerates the summary table's
metric columns; the `secs_per_origin` column is machine- and load-dependent and is not
part of the reproduction check. The poly3 rival's blow-ups are a property of unclipped
cubic extrapolation on out-of-range covariates, not of the foundation models; read the
clean-228 table beside the mean.
