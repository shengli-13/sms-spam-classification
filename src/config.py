"""Shared paths and constants for the SMS spam project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
LOGS_DIR = ARTIFACTS_DIR / "logs"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
REPORT_DIR = ROOT / "report"

RAW_TSV = RAW_DIR / "SMSSpamCollection"
RAW_ZIP = RAW_DIR / "sms_spam_collection.zip"
DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
RAW_ZIP_SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"

SEED = 42
MAX_LEN = 80
MIN_FREQ = 2
MAX_VOCAB = 12000
SPECIAL_TOKENS = ["<pad>", "<unk>"]

LABEL2ID = {"ham": 0, "spam": 1}
ID2LABEL = {0: "ham", 1: "spam"}


def ensure_dirs() -> None:
    for path in [
        PROCESSED_DIR,
        ARTIFACTS_DIR,
        CHECKPOINT_DIR,
        FIGURES_DIR,
        LOGS_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
        REPORT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
