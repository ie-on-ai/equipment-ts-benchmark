# Pre-registered held-back splits

These manifests are the authors' draws of 2026-11-28, made in their R workbench
**before any held-back outcome was read**, and committed here so reproduction does
not depend on re-deriving another language's random number generator.

| Dataset | Draw | Held | Scored |
|---|---|---|---|
| MATR fast-charge | units (barcodes, continuations joined) sorted by barcode within starting batch; seeded halves, seed `20261128 + batch number` | 68 | 65 (3 censored: stopped before end of life) |
| HUST LFP | seeded thirds per protocol group, seed `20261128 + group` | 50 | 50 |
| Tongji/KIT | seeded halves per stratum (type x condition), seed `20261128 + stratum number` | 69 | 54 (15 censored); 5 of the 54 are too short to reach two evaluation points and count as missed for every method |

**Row order is the evaluation order**: the order in which walk-forward windows are
batched for the forecasters. It is part of the protocol, not a convenience.

Censored units carry no end-of-life and are outside every share; they are reported
apart by the runner. The manifests contain only public dataset identifiers.