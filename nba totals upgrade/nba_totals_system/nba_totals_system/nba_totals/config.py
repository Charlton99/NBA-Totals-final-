from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
GAME_CACHE = DATA_DIR / "team_game_logs.csv"
FEATURE_CACHE = DATA_DIR / "training_features.csv"
MODEL_FILE = MODEL_DIR / "totals_model.joblib"
META_FILE = MODEL_DIR / "model_meta.json"
MIN_EDGE = 4.0
DEFAULT_SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26", "2026-27"]
ROLL_WINDOWS = (5, 10)
