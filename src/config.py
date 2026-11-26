"""Shared paths and constants for the Cancer-Biomarker-AI project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = ROOT / "models"

LABELED_MATRIX = DATA_DIR / "labeled_expression_matrix.csv"   # produced in Week 1
CLEAN_MATRIX = DATA_DIR / "clean_matrix.pkl"                  # produced by preprocess.py
FEATURE_ANNOTATION = DATA_DIR / "feature_annotation.csv"      # probe -> gene symbol

META_COLS = ["sample_id", "label", "class", "subtype"]
RANDOM_STATE = 42

for _d in (DATA_DIR, RAW_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)
