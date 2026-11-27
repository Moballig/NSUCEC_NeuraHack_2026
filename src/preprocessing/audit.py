"""Phase 1: Data audit for sample.csv and test.csv."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from src.utils.constants import DATA_PROCESSED_DIR, LABELS, SAMPLE_CSV, TECHNIQUES, TEST_CSV
from src.utils.io import read_csv_rows, write_json

BANGLA_RE = re.compile(r"[\u0980-\u09FF]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
URL_RE = re.compile(r"(?:https?|hxxps?)://\S+", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d")

BANGLISH_CUES = re.compile(
    r"\b(apni|apnar|taka|korun|korte|bolen|bhai|bhul|vul|ferot|jitechen|"
    r"ghor|bose|din|hoyeche|hobe|na|eta|ami|amake|tomar|kotha|ekta|"
    r"amar|apni|ekhon|atke|ase|parben|korben|korbo|dibo|pathaisi)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Classify text roughly as bangla, english, banglish, mixed, or noise."""
    has_bn = bool(BANGLA_RE.search(text))
    has_en = bool(ASCII_LETTER_RE.search(text))
    if has_bn and has_en:
        return "mixed"
    if has_bn:
        return "bangla"
    if has_en:
        if BANGLISH_CUES.search(text):
            return "banglish"
        return "english"
    return "other"


def audit_sample(rows: list[dict[str, str]]) -> dict:
    """Compute distribution, crosstabs, conversation, and language statistics."""
    null_counts = Counter()
    label_counts = Counter()
    technique_counts = Counter()
    action_counts = Counter()
    label_x_action = defaultdict(Counter)
    label_x_techniques = defaultdict(Counter)
    rule_violations = []

    conv_msg_counts = []
    lang_counts = Counter()
    zero_width_rows = 0
    cyrillic_rows = 0
    url_rows = 0
    digit_rows = 0

    for row in rows:
        for col, val in row.items():
            if val is None or val.strip() == "":
                null_counts[col] += 1

        label = int(row["label"])
        action = int(row["action"])
        tech_str = row["techniques"].strip()
        text = row["text"]

        label_counts[label] += 1
        action_counts[action] += 1
        label_x_action[str(label)][str(action)] += 1
        label_x_techniques[str(label)][tech_str] += 1

        if tech_str == "NONE":
            technique_counts["NONE"] += 1
        else:
            for t in tech_str.split("|"):
                technique_counts[t] += 1

        if label in (0, 5) and (tech_str != "NONE" or action != 0):
            rule_violations.append({"id": row["id"], "label": label, "techniques": tech_str, "action": action})

        msgs = text.split("|||")
        conv_msg_counts.append(len(msgs))
        lang_counts[detect_language(text)] += 1
        if ZERO_WIDTH_RE.search(text):
            zero_width_rows += 1
        if CYRILLIC_RE.search(text):
            cyrillic_rows += 1
        if URL_RE.search(text):
            url_rows += 1
        if DIGIT_RE.search(text):
            digit_rows += 1

    conv_rows = sum(1 for c in conv_msg_counts if c > 1)
    return {
        "row_count": len(rows),
        "columns": list(rows[0].keys()) if rows else [],
        "null_counts": dict(null_counts),
        "label_distribution": {
            f"{k} ({LABELS[k]})": label_counts[k] for k in sorted(LABELS)
        },
        "technique_counts": {k: technique_counts[k] for k in [*TECHNIQUES, "NONE"]},
        "action_counts": {str(k): action_counts[k] for k in sorted(action_counts)},
        "label_x_action": {k: dict(v) for k, v in sorted(label_x_action.items())},
        "label_x_techniques": {k: dict(v) for k, v in sorted(label_x_techniques.items())},
        "class_0_5_rule_violations": rule_violations,
        "conversations": {
            "multi_message_rows": conv_rows,
            "single_message_rows": len(rows) - conv_rows,
            "max_messages": max(conv_msg_counts) if conv_msg_counts else 0,
            "avg_messages": round(sum(conv_msg_counts) / len(conv_msg_counts), 2) if conv_msg_counts else 0.0,
        },
        "language_distribution": dict(lang_counts),
        "artifacts": {
            "zero_width_rows": zero_width_rows,
            "cyrillic_lookalike_rows": cyrillic_rows,
            "url_rows": url_rows,
            "digit_rows": digit_rows,
        },
    }


def audit_test_metadata(path: Path) -> dict:
    """Stream test.csv to count rows, empty texts, conversations, and languages."""
    import csv

    total = 0
    empty_text = 0
    conv_rows = 0
    max_msgs = 0
    lang_counts = Counter()

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        for row in reader:
            total += 1
            text = row.get("text") or ""
            if not text.strip():
                empty_text += 1
            n_msgs = text.count("|||") + 1
            if n_msgs > 1:
                conv_rows += 1
            if n_msgs > max_msgs:
                max_msgs = n_msgs
            lang_counts[detect_language(text)] += 1

    return {
        "row_count": total,
        "columns": columns,
        "empty_text_rows": empty_text,
        "multi_message_rows": conv_rows,
        "max_messages": max_msgs,
        "language_distribution": dict(lang_counts),
    }


def run_audit() -> dict:
    """Run full Phase 1 audit and persist to data/processed/data_audit.json."""
    sample_rows = read_csv_rows(SAMPLE_CSV)
    report = {
        "sample": audit_sample(sample_rows),
        "test": audit_test_metadata(TEST_CSV),
    }
    out_path = DATA_PROCESSED_DIR / "data_audit.json"
    write_json(out_path, report)
    return report


if __name__ == "__main__":
    result = run_audit()
    s = result["sample"]
    t = result["test"]
    print(f"Sample rows: {s['row_count']} | Nulls: {s['null_counts']}")
    print("Labels:", s["label_distribution"])
    print("Rule violations (0/5 != NONE/0):", len(s["class_0_5_rule_violations"]))
    print("Sample convs:", s["conversations"], "| Langs:", s["language_distribution"])
    print("Sample artifacts:", s["artifacts"])
    print(f"Test rows: {t['row_count']} | Empty: {t['empty_text_rows']} | Multi-msg: {t['multi_message_rows']} (max {t['max_messages']})")
    print("Test langs:", t["language_distribution"])
