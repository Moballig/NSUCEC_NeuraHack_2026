"""Phase 7.3: Isotonic regression (PAVA) confidence calibration on OOF predictions."""

import json
from pathlib import Path

from src.utils.constants import CONFIGS_DIR
from src.validation.metrics import calibration_score


class IsotonicCalibrator:
    """Pure-Python Pool Adjacent Violators (PAVA) isotonic calibrator."""

    def __init__(self, low: float = 0.05, high: float = 0.98) -> None:
        self.low = low
        self.high = high
        self.xs: list[float] = []
        self.ys: list[float] = []

    def fit(self, raw_confs: list[float], is_correct: list[int]) -> "IsotonicCalibrator":
        pairs = sorted(zip(raw_confs, is_correct), key=lambda p: p[0])
        # Each block: [sum_y, count, min_x, max_x]
        blocks: list[list[float]] = []
        for x, y in pairs:
            blocks.append([float(y), 1.0, float(x), float(x)])
            while len(blocks) >= 2:
                avg_prev = blocks[-2][0] / blocks[-2][1]
                avg_curr = blocks[-1][0] / blocks[-1][1]
                if avg_prev > avg_curr:
                    b2 = blocks.pop()
                    b1 = blocks[-1]
                    b1[0] += b2[0]
                    b1[1] += b2[1]
                    b1[3] = b2[3]
                else:
                    break

        self.xs = [b[3] for b in blocks]
        # Laplace smoothing avoids 0.98 collapse when OOF sample accuracy is near 100%
        self.ys = [max(self.low, min(self.high, (b[0] + 0.5) / (b[1] + 1.0))) for b in blocks]
        return self

    def transform_one(self, conf: float) -> float:
        if not self.xs:
            return max(self.low, min(self.high, conf))
        if conf <= self.xs[0]:
            return round(self.ys[0], 4)
        for i in range(1, len(self.xs)):
            if conf <= self.xs[i]:
                return round(self.ys[i], 4)
        return round(self.ys[-1], 4)

    def transform(self, raw_confs: list[float]) -> list[float]:
        return [self.transform_one(c) for c in raw_confs]

    def save(self, path: Path | None = None) -> None:
        dst = path or (CONFIGS_DIR / "calibrator.json")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w", encoding="utf-8") as f:
            json.dump({"low": self.low, "high": self.high, "xs": self.xs, "ys": self.ys}, f, indent=2)

    @classmethod
    def load(cls, path: Path | None = None) -> "IsotonicCalibrator":
        src = path or (CONFIGS_DIR / "calibrator.json")
        with open(src, "r", encoding="utf-8") as f:
            d = json.load(f)
        obj = cls(low=d["low"], high=d["high"])
        obj.xs = d["xs"]
        obj.ys = d["ys"]
        return obj


def evaluate_calibration(y_true: list[int], y_pred: list[int], raw_confs: list[float]) -> dict:
    """Fit PAVA calibrator and report raw vs calibrated Brier scores."""
    is_correct = [1 if t == p else 0 for t, p in zip(y_true, y_pred)]
    cal = IsotonicCalibrator().fit(raw_confs, is_correct)
    cal_confs = cal.transform(raw_confs)
    raw_metrics = calibration_score(y_true, y_pred, raw_confs)
    cal_metrics = calibration_score(y_true, y_pred, cal_confs)
    cal.save()
    return {
        "raw_brier": round(raw_metrics["brier"], 4),
        "raw_calibration": round(raw_metrics["calibration"], 4),
        "calibrated_brier": round(cal_metrics["brier"], 4),
        "calibrated_score": round(cal_metrics["calibration"], 4),
    }
