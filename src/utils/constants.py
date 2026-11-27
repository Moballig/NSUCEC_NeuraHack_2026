"""Shared constants for ScamShield BD."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CONFIGS_DIR = ROOT_DIR / "configs"
OUTPUTS_DIR = ROOT_DIR / "outputs"

SAMPLE_CSV = DATA_RAW_DIR / "sample.csv"
TEST_CSV = DATA_RAW_DIR / "test.csv"
SAMPLE_SUB_CSV = DATA_RAW_DIR / "sample_submission.csv"

LABELS = {
    0: "Legitimate",
    1: "MFS/OTP scam",
    2: "Prize/lottery scam",
    3: "Fake job/investment",
    4: "Delivery/parcel phishing",
    5: "Promotional spam",
}

PRIORITY_ORDER = [1, 2, 4, 3, 5, 0]
TECHNIQUES = ["T1", "T2", "T3", "T4", "T5", "T6"]
ACTIONS = [0, 1, 2, 3, 4, 5]
RANDOM_SEED = 42
