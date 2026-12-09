# Contributing

Contributions, issue reports, and additional open-licensed equipment benchmarks are welcome.

## Benchmark Rules

1. **Public, open-licensed datasets only** (`CC BY 4.0`, `Etalab-2.0`, `CC0`, or equivalent). Raw data files are never committed; add official source URLs, licenses, citations, and SHA-256 checksums to `manifests/datasets.json`.
2. **Pre-registered splits and zero batch leakage:** Walk-forward splits must be deterministic and declared before scoring. Models whose batch inference attends across series (such as Chronos-3's default `cross_learning=True`) must explicitly disable cross-series batch attention (`cross_learning=False`) during walk-forward evaluation.
3. **Plain rivals alongside foundation models:** Every task must score plain statistical baselines (persistence, linear trend / quadratic, or ridge regression using identical covariates) on the exact same origins.
4. **Explicit model license boundaries:** Preserve upstream model weight licenses in `manifests/models.json`. Any non-Apache / conditional-license checkpoint (such as Mistral Timestral-209M's Modified MIT `<$20M/mo` revenue clause) must remain gated behind `--all` so `--apache-only` runs strictly Apache-2.0 checkpoints.

## Authorship & Tooling Note

Benchmark design, pre-registered protocols, engineering review, and final publication decisions are owned by the repository maintainer (Kay Park). Code, tests and documentation were written with AI coding agents under the maintainer's direction. Before publication the results were checked with the unit tests, a cell-by-cell comparison against the reference tables, and read-only reviews by separate AI agent sessions (not human reviewers).
