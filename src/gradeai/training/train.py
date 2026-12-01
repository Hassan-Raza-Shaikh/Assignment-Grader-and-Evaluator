"""Training loop.

train(cfg, seed) -> run_dir. Steps: set_seed, load train/val splits (never the shifted set),
build model, AdamW + weight decay, early stopping on validation QWK, save best weights,
write config.yaml, seed, git commit hash, metrics.json and val predictions to experiments/results/<run_id>/.

TODO (Phase 2).
"""
