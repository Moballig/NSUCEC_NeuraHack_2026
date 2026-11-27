"""Regression tests for Task D confidence calibration."""

import statistics
import unittest

from src.calibration.calibrate import evaluate_calibration
from src.utils.constants import CONFIGS_DIR


class TestCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.path = CONFIGS_DIR / "calibrator.json"
        cls.before_bytes = cls.path.read_bytes() if cls.path.exists() else None
        cls.before_mtime = cls.path.stat().st_mtime_ns if cls.path.exists() else None
        # Real fit: sample OOF rows + cross-fitted holdout signals (~35s).
        cls.stats, cls.cal = evaluate_calibration([0, 1, 2, 3], [0, 1, 2, 4], [0.55, 0.7, 0.8, 0.9])
        cls.after_bytes = cls.path.read_bytes() if cls.path.exists() else None
        cls.after_mtime = cls.path.stat().st_mtime_ns if cls.path.exists() else None

    def test_pool_has_heldout_signals_with_errors(self) -> None:
        self.assertGreaterEqual(self.stats["pool_size"], 395)
        self.assertGreaterEqual(self.stats["pool_errors"], 25)

    def test_calibrator_is_non_constant_monotone_and_bounded(self) -> None:
        sweep = [round(0.5 + 0.01 * i, 2) for i in range(50)]
        out = self.cal.transform(sweep)
        self.assertGreaterEqual(len(set(out)), 5)
        self.assertGreaterEqual(statistics.stdev(out), 0.03)
        self.assertEqual(out, sorted(out))
        self.assertTrue(all(0.05 <= v <= 0.98 for v in out))

    def test_evaluate_calibration_does_not_write_config(self) -> None:
        self.assertEqual(self.before_bytes, self.after_bytes)
        self.assertEqual(self.before_mtime, self.after_mtime)


if __name__ == "__main__":
    unittest.main()
