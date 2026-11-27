"""Tests for Phase 1: audit, CV folds, and evaluation metrics."""

import unittest

from src.utils.constants import CONFIGS_DIR, DATA_PROCESSED_DIR, SAMPLE_CSV
from src.utils.io import read_csv_rows, read_json
from src.validation.metrics import calibration_score, evaluate_all, macro_f1, technique_macro_f1


class TestPhase1(unittest.TestCase):
    def test_audit_exists_and_valid(self) -> None:
        audit = read_json(DATA_PROCESSED_DIR / "data_audit.json")
        self.assertEqual(audit["sample"]["row_count"], 86)
        self.assertEqual(audit["sample"]["class_0_5_rule_violations"], [])
        self.assertEqual(audit["test"]["row_count"], 500000)

    def test_cv_folds_cover_all_rows(self) -> None:
        rows = read_csv_rows(SAMPLE_CSV)
        cv = read_json(CONFIGS_DIR / "cv_folds.json")
        self.assertEqual(cv["n_splits"], 5)
        self.assertEqual(cv["total_rows"], len(rows))
        all_indices = [idx for fold in cv["folds_by_index"] for idx in fold]
        self.assertEqual(sorted(all_indices), list(range(len(rows))))
        self.assertEqual(len(cv["id_to_fold"]), len(rows))

    def test_metrics_perfect_and_partial(self) -> None:
        self.assertAlmostEqual(macro_f1([0, 1, 2], [0, 1, 2]), 1.0)
        self.assertAlmostEqual(macro_f1([0, 1], [1, 0]), 0.0)
        self.assertAlmostEqual(technique_macro_f1(["T1|T2", "NONE"], ["T1|T2", "NONE"]), 1.0)
        cal = calibration_score([0, 1], [0, 0], [1.0, 1.0])
        self.assertAlmostEqual(cal["brier"], 0.5)
        self.assertAlmostEqual(cal["calibration"], 0.5)
        summary = evaluate_all([0, 1], [0, 1], ["NONE", "T1"], ["NONE", "T1"], [0, 1], [0, 1], [1.0, 1.0])
        self.assertAlmostEqual(summary["observable_composite"], 1.0)


if __name__ == "__main__":
    unittest.main()
