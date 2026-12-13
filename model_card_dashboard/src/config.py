"""Central configuration so every tunable value lives in one place."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "mammography.csv"
DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/mammography.csv"
OUTPUT_DIR = ROOT / "outputs"

FEATURE_NAMES = ["area", "grayscale_mean", "gradient_strength", "noise_fluctuation",
                 "contrast", "shape_descriptor"]
TARGET_NAME = "calcification"  # 1 = micro-calcification (positive, rare), 0 = benign


@dataclass(frozen=True)
class Config:
    random_state: int = 42
    test_size: float = 0.25
    cv_folds: int = 5
    default_threshold: float = 0.5
    # Illustrative business costs: a missed finding is far worse than a false alarm.
    cost_false_negative: float = 100.0
    cost_false_positive: float = 5.0
