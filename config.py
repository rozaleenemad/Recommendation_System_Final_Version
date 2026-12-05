from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
FIGURES = PROJECT_ROOT / "figures"

RANDOM_STATE = 42


def ensure_directories():
    for path in (DATA_RAW, DATA_PROCESSED, ARTIFACTS, FIGURES):
        path.mkdir(parents=True, exist_ok=True)