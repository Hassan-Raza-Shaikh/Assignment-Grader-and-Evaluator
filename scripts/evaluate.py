"""Evaluate a trained run on val, test, or (once, at the end) the locked shifted set.

Usage: python scripts/evaluate.py --run experiments/results/<run_id> [--split test|shifted]
"""

from __future__ import annotations

import argparse

from gradeai.training.train import evaluate_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test", "shifted"])
    args = parser.parse_args()
    evaluate_run(args.run, split=args.split)


if __name__ == "__main__":
    main()
