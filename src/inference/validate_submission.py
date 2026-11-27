"""Phase 8.2: Validate submission.csv format against sample_submission.csv and rules."""

import csv
from collections import Counter
from pathlib import Path

from src.utils.constants import OUTPUTS_DIR, SAMPLE_SUB_CSV, TECHNIQUES

SUBMISSION_PATH = OUTPUTS_DIR / "submissions" / "submission.csv"
VALID_TECHS = set(TECHNIQUES)
EXPECTED_HEADER = ["id", "label", "techniques", "action", "confidence"]


def validate_submission(sub_path: Path = SUBMISSION_PATH, template_path: Path = SAMPLE_SUB_CSV) -> tuple[bool, list[str], dict]:
    """Validate submission CSV format, IDs, ranges, and class 0/5 rules."""
    errors: list[str] = []

    with open(template_path, "r", encoding="utf-8", newline="") as ft:
        expected_ids = [r["id"] for r in csv.DictReader(ft)]

    seen_ids: list[str] = []
    label_counts: Counter[int] = Counter()
    action_counts: Counter[int] = Counter()

    with open(sub_path, "r", encoding="utf-8", newline="") as fs:
        reader = csv.reader(fs)
        header = next(reader, None)
        if header != EXPECTED_HEADER:
            errors.append(f"Header mismatch: got {header}, expected {EXPECTED_HEADER}")
            return False, errors, {}

        for row_num, cols in enumerate(reader, start=2):
            if len(cols) != 5:
                errors.append(f"Row {row_num}: expected 5 columns, got {len(cols)}")
                if len(errors) >= 10:
                    break
                continue
            rid, lbl_s, tech_s, act_s, conf_s = cols
            seen_ids.append(rid)

            if not lbl_s.isdigit() or int(lbl_s) not in range(6):
                errors.append(f"Row {row_num}: invalid label {lbl_s!r}")
            else:
                lbl = int(lbl_s)
                label_counts[lbl] += 1

            if tech_s != "NONE":
                parts = tech_s.split("|")
                if not parts or any(p not in VALID_TECHS for p in parts) or len(parts) != len(set(parts)):
                    errors.append(f"Row {row_num}: invalid techniques {tech_s!r}")

            if not act_s.isdigit() or int(act_s) not in range(6):
                errors.append(f"Row {row_num}: invalid action {act_s!r}")
            else:
                act = int(act_s)
                action_counts[act] += 1

            try:
                conf = float(conf_s)
                if not (0.0 <= conf <= 1.0):
                    errors.append(f"Row {row_num}: confidence out of [0,1]: {conf}")
            except ValueError:
                errors.append(f"Row {row_num}: non-float confidence {conf_s!r}")

            if len(errors) >= 20:
                break

    if seen_ids != expected_ids:
        errors.append(f"ID mismatch: seen {len(seen_ids)} vs expected {len(expected_ids)}")

    summary = {
        "rows": len(seen_ids),
        "label_distribution": {str(k): label_counts[k] for k in sorted(label_counts)},
        "action_distribution": {str(k): action_counts[k] for k in sorted(action_counts)},
    }
    return len(errors) == 0, errors, summary


if __name__ == "__main__":
    ok, errs, info = validate_submission()
    print("STATUS:", "PASS" if ok else "FAIL")
    print("Summary:", info)
    if errs:
        for e in errs:
            print("  ERR:", e)
        raise SystemExit(1)
