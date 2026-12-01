"""Evaluate a trained run on val, test, or (once, at the end) the locked shifted set.

Usage: python scripts/evaluate.py --run experiments/results/<run_id> [--split test|shifted]
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test", "shifted"])
    args = parser.parse_args()
    # TODO (Phase 2): load model + config from run dir, predict, gradeai.evaluation.metrics.all_metrics,
    # write metrics_<split>.json. For 'shifted' use gradeai.data.shifted.load_shifted_test(purpose=...).
    raise NotImplementedError(f"evaluation not implemented yet ({args.run}, {args.split})")


if __name__ == "__main__":
    main()
