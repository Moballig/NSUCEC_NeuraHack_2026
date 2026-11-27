"""Phase 4.3-4.4: Validate synthetic data and merge with sample.csv -> train_augmented.csv."""

import csv
from collections import Counter
from pathlib import Path

from src.utils.constants import ACTIONS, ROOT_DIR, SAMPLE_CSV, TECHNIQUES
from src.utils.io import read_csv_rows

SYNTHETIC_CSV = ROOT_DIR / "data" / "synthetic" / "synthetic_train.csv"
AUGMENTED_CSV = ROOT_DIR / "data" / "augmented" / "train_augmented.csv"
VALID_TECHS = set(TECHNIQUES)


def clean_techniques(tech_str: str, label: int) -> str:
    """Normalize and validate techniques field against competition rules."""
    if label in (0, 5):
        return "NONE"
    parts = [p.strip().upper() for p in tech_str.split("|") if p.strip().upper() in VALID_TECHS]
    ordered = [t for t in TECHNIQUES if t in parts]
    return "|".join(ordered) if ordered else "NONE"


def validate_and_merge(
    sample_path: Path = SAMPLE_CSV,
    synthetic_path: Path = SYNTHETIC_CSV,
    out_path: Path = AUGMENTED_CSV,
) -> dict:
    """Validate synthetic rows, deduplicate, and merge with sample.csv."""
    sample_rows = read_csv_rows(sample_path)
    synth_rows = read_csv_rows(synthetic_path)

    seen_texts = {r["text"].strip().lower() for r in sample_rows}
    valid_synth = []
    dropped = Counter()

    for r in synth_rows:
        text = (r.get("text") or "").strip()
        if len(text) < 5:
            dropped["too_short"] += 1
            continue
        key = text.lower()
        if key in seen_texts:
            dropped["duplicate"] += 1
            continue
        try:
            label = int(r["label"])
            action = int(r["action"])
        except (KeyError, ValueError):
            dropped["bad_int"] += 1
            continue
        if label not in range(6) or action not in ACTIONS:
            dropped["out_of_range"] += 1
            continue
        if label in (0, 5):
            action = 0
        tech = clean_techniques(r.get("techniques", "NONE"), label)
        if label in (1, 2, 3, 4) and tech == "NONE":
            # Assign minimal sensible default if LLM omitted technique
            tech = {1: "T2", 2: "T4", 3: "T6", 4: "T3"}[label]

        seen_texts.add(key)
        valid_synth.append({
            "id": r["id"],
            "text": text,
            "label": str(label),
            "techniques": tech,
            "action": str(action),
        })

    merged = [
        {
            "id": r["id"],
            "text": r["text"],
            "label": r["label"],
            "techniques": r["techniques"],
            "action": r["action"],
        }
        for r in sample_rows
    ] + valid_synth

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "text", "label", "techniques", "action"])
        writer.writeheader()
        writer.writerows(merged)

    label_dist = Counter(int(r["label"]) for r in merged)
    return {
        "sample_rows": len(sample_rows),
        "synthetic_raw": len(synth_rows),
        "synthetic_kept": len(valid_synth),
        "synthetic_dropped": dict(dropped),
        "augmented_total": len(merged),
        "label_distribution": {str(k): label_dist[k] for k in sorted(label_dist)},
    }


if __name__ == "__main__":
    stats = validate_and_merge()
    print("Validation & Merge stats:", stats)
