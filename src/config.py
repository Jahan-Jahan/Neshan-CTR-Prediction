"""Project-wide settings. Paths are relative to the repo root so the code runs on Windows and Linux."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("NESHAN_DATA", ROOT / "data"))
ARTIFACTS_DIR = ROOT / "artifacts"   # pickles / models: large, git-ignored
REPORTS_DIR = ROOT / "reports"       # metrics + figures: committed, shown in README

SEED = 42

# Chronological split on the last 7 days: 4 days validation (early stopping), 3 days test (reported once).
VAL_DAYS = 4
TEST_DAYS = 3

# Smoothing strength (pseudo-impressions) for past-only target statistics.
SMOOTH_M = {"pt": 20.0, "cat": 100.0, "term": 30.0, "pt_term": 10.0, "cat_term": 30.0}

# Public holidays inside the data window (Gregorian dates). VERIFY against the Iranian calendar.
HOLIDAYS = {"2025-04-01", "2025-04-02"}
