"""Tests for Phase 6 ensemble, Phase 7 calibration, and Phase 8 validator."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.calibration.calibrate import IsotonicCalibrator
from src.inference.validate_submission import validate_submission
from src.models.ensemble import predict_full_row


class TestPhase6To8(unittest.TestCase):
    def test_isotonic_calibrator_monotonic_and_bounded(self) -> None:
        cal = IsotonicCalibrator().fit([0.2, 0.4, 0.6, 0.8], [0, 1, 0, 1])
        vals = cal.transform([0.1, 0.5, 0.9])
        self.assertTrue(all(0.05 <= v <= 0.98 for v in vals))
        self.assertLessEqual(vals[0], vals[1])
        self.assertLessEqual(vals[1], vals[2])

    def test_ensemble_predict_row_and_validator(self) -> None:
        res = predict_full_row("send bkash pin and otp", {"clean_text": "send bkash pin and otp", "noise_ratio": 0.0})
        self.assertEqual(res["label"], 1)
        self.assertEqual(res["action"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            tmpl = p / "tmpl.csv"
            sub = p / "sub.csv"
            with open(tmpl, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "label", "techniques", "action", "confidence"])
                w.writerow(["20001", "0", "NONE", "0", "0.5"])
            with open(sub, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "label", "techniques", "action", "confidence"])
                w.writerow(["20001", "1", "T1|T2", "1", "0.91"])
            ok, errs, _ = validate_submission(sub, tmpl)
            self.assertTrue(ok, errs)


if __name__ == "__main__":
    unittest.main()
