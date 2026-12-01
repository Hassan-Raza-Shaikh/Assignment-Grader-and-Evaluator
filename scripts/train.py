"""Train one config with one seed.

Usage: python scripts/train.py --config configs/experiments/baseline_minilm.yaml --seed 0
"""

import argparse

from gradeai.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(args.config)
    # TODO (Phase 2): from gradeai.training.train import train; train(cfg, args.seed)
    raise NotImplementedError(f"training not implemented yet (config '{cfg.get('name')}', seed {args.seed})")


if __name__ == "__main__":
    main()
