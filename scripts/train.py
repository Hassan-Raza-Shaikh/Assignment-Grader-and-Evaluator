"""Train one config with one seed.

Usage: python scripts/train.py --config configs/experiments/baseline_minilm.yaml --seed 0
"""

from __future__ import annotations

import argparse

from gradeai.training.train import train
from gradeai.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_dir = train(cfg, seed=args.seed)
    print(f"Finished training. Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
