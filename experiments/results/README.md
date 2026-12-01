# Experiment results

Each run writes `experiments/results/<run_id>/` (git-ignored: may contain weights):

- `config.yaml`: fully resolved config (after `inherit`)
- `meta.json`: seed, git commit, start/end time, device, parameter count
- `metrics.json`: validation and test metrics
- `predictions.csv`: example_id, true level, predicted level, probabilities

`run_id` format: `<config name>_seed<k>_<YYYYmmdd-HHMM>`.

`summary/` IS committed: aggregated mean ± std tables, Pareto plots, reliability diagrams, and the
figures used in the report. Every number in `summary/` must be reproducible from a run folder.
`shifted_access_log.csv` records every access to the locked shifted test set.
