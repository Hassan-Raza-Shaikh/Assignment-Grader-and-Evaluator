"""Project paths, resolved from the repository root so scripts work from any working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
SHIFTED_DIR = DATA_DIR / "shifted_test"
RESULTS_DIR = ROOT / "experiments" / "results"
