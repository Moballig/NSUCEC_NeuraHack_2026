"""Phase 2.3: Batch preprocess sample.csv and test.csv into data/processed/."""

import csv
import time
from pathlib import Path

from src.preprocessing.conversation import parse_conversation
from src.preprocessing.normalize import normalize_text
from src.utils.constants import DATA_PROCESSED_DIR, SAMPLE_CSV, TEST_CSV

OUT_FIELDS = [
    "id",
    "clean_text",
    "last_message",
    "num_messages",
    "has_link",
    "has_digits",
    "emoji_count",
    "noise_ratio",
]


def process_file(src_path: Path, dst_path: Path, keep_labels: bool = False) -> int:
    """Stream CSV, normalize text & parse conversations, write processed CSV."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fields = OUT_FIELDS + (["label", "techniques", "action"] if keep_labels else [])
    count = 0

    with (
        open(src_path, "r", encoding="utf-8", newline="") as fin,
        open(dst_path, "w", encoding="utf-8", newline="") as fout,
    ):
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()

        for row in reader:
            raw_text = row.get("text") or ""
            joined, last_msg, num_msgs = parse_conversation(raw_text)
            clean_full, meta = normalize_text(joined)
            clean_last, _ = normalize_text(last_msg)

            out_row = {
                "id": row["id"],
                "clean_text": clean_full,
                "last_message": clean_last,
                "num_messages": num_msgs,
                "has_link": meta["has_link"],
                "has_digits": meta["has_digits"],
                "emoji_count": meta["emoji_count"],
                "noise_ratio": meta["noise_ratio"],
            }
            if keep_labels:
                out_row["label"] = row["label"]
                out_row["techniques"] = row["techniques"]
                out_row["action"] = row["action"]

            writer.writerow(out_row)
            count += 1
    return count


def run_all() -> None:
    t0 = time.perf_counter()
    n_sample = process_file(SAMPLE_CSV, DATA_PROCESSED_DIR / "sample_clean.csv", keep_labels=True)
    t1 = time.perf_counter()
    n_test = process_file(TEST_CSV, DATA_PROCESSED_DIR / "test_clean.csv", keep_labels=False)
    t2 = time.perf_counter()
    print(f"sample_clean.csv: {n_sample} rows in {t1 - t0:.2f}s")
    print(f"test_clean.csv: {n_test} rows in {t2 - t1:.2f}s")


if __name__ == "__main__":
    run_all()
