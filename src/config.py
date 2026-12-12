"""Paramètres communs du projet : chemins et graine aléatoire."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

CLEAN_FILE = PROCESSED_DIR / "cicids2017_clean.parquet"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

LABEL_COL = "Label"
BENIGN_LABEL = "BENIGN"
