"""Tests for Phase 4 Groq dotenv/parser and synthetic validation/merge."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.features.synthetic_gen import _parse_items
from src.validation.validate_synthetic import validate_and_merge


class TestPhase4(unittest.TestCase):
    def test_parse_items_enforces_class_0_5_rules(self) -> None:
        raw = '{"items": [{"text": "Hello offer", "label": 5, "techniques": "T1", "action": 3}]}'
        items = _parse_items(raw, expected_label=5)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["techniques"], "NONE")
        self.assertEqual(items[0]["action"], 0)

    def test_validate_and_merge_dedup_and_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            s_path = p / "sample.csv"
            syn_path = p / "syn.csv"
            out_path = p / "aug.csv"
            fields = ["id", "text", "label", "techniques", "action"]
            with open(s_path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerow({"id": "10001", "text": "Your OTP is 1234", "label": "0", "techniques": "NONE", "action": "0"})
            with open(syn_path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerow({"id": "90001", "text": "Your OTP is 1234", "label": "0", "techniques": "NONE", "action": "0"})
                w.writerow({"id": "90002", "text": "bKash PIN din", "label": "1", "techniques": "T2|T1", "action": "1"})

            stats = validate_and_merge(s_path, syn_path, out_path)
            self.assertEqual(stats["sample_rows"], 1)
            self.assertEqual(stats["synthetic_kept"], 1)
            self.assertEqual(stats["augmented_total"], 2)


if __name__ == "__main__":
    unittest.main()
