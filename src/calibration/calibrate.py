"""Phase 7.3: Isotonic regression (PAVA) confidence calibration on OOF predictions."""

import json
import random
from pathlib import Path

from src.features.tfidf_features import TfidfVectorizerLite, extract_meta_features
from src.models.ensemble import predict_full_row
from src.models.task_a import SYNTHETIC_CSV, SparseMultinomialLR, _preprocess_row
from src.utils.constants import CONFIGS_DIR, DATA_PROCESSED_DIR, RANDOM_SEED
from src.utils.io import read_csv_rows
from src.validation.metrics import calibration_score

N_FOLDS = 5
# Fixed pseudo-count for shrinkage: (avg*SHRINK + 0.5)/(SHRINK + 1) is monotone in the
# block average, unlike per-block Laplace whose strength varies with block size (which
# silently broke isotonic monotonicity and collapsed everything to a single value).
SHRINK = 10.0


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
        # Shrink each block average toward 0.5 with a fixed pseudo-count so values
        # differ per block while staying non-decreasing across blocks.
        self.ys = [
            max(self.low, min(self.high, (SHRINK * (b[0] / b[1]) + 0.5) / (SHRINK + 1.0)))
            for b in blocks
        ]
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


def crossfit_correctness_signals() -> tuple[list[float], list[int]]:
    """Cross-fitted (raw_confidence, is_correct) pairs for every labeled row.

    5-fold split (seed 42) over sample_clean + synthetic: each fold's temporary
    model never sees its held-out rows, so the correctness signals contain real
    errors. Only the temporary models are discarded; the production artifacts in
    configs/ are never written here.
    """
    rows = read_csv_rows(DATA_PROCESSED_DIR / "sample_clean.csv")
    rows = rows + [_preprocess_row(r) for r in read_csv_rows(SYNTHETIC_CSV)]
    idx = list(range(len(rows)))
    random.Random(RANDOM_SEED).shuffle(idx)
    folds = [idx[i::N_FOLDS] for i in range(N_FOLDS)]

    confs: list[float] = []
    correct: list[int] = []
    for fold_idx, val_idx in enumerate(folds):
        val_set = set(val_idx)
        train_rows = [r for i, r in enumerate(rows) if i not in val_set]
        vec = TfidfVectorizerLite(max_features=30000, min_df=2).fit([r["clean_text"] for r in train_rows])
        clf = SparseMultinomialLR(lr=0.3, l2=1e-4, epochs=30, seed=RANDOM_SEED + fold_idx).fit(
            [vec.transform_row(r["clean_text"], extract_meta_features(r)) for r in train_rows],
            [int(r["label"]) for r in train_rows],
        )
        for i in val_idx:
            r = rows[i]
            res = predict_full_row(r["clean_text"], r, vec=vec, clf=clf)
            confs.append(res["raw_confidence"])
            correct.append(1 if res["label"] == int(r["label"]) else 0)
    return confs, correct


def evaluate_calibration(y_true: list[int], y_pred: list[int], raw_confs: list[float]) -> tuple[dict, IsotonicCalibrator]:
    """Fit PAVA calibrator on sample OOF + cross-fitted holdout signals; report Brier scores.

    Pure evaluation: never writes configs/calibrator.json. Callers persist the
    artifact themselves via cal.save().
    """
    is_correct = [1 if t == p else 0 for t, p in zip(y_true, y_pred)]
    xf_confs, xf_correct = crossfit_correctness_signals()
    pool_confs = raw_confs + xf_confs
    pool_correct = is_correct + xf_correct
    cal = IsotonicCalibrator().fit(pool_confs, pool_correct)
    cal_confs = cal.transform(raw_confs)
    raw_metrics = calibration_score(y_true, y_pred, raw_confs)
    cal_metrics = calibration_score(y_true, y_pred, cal_confs)
    return {
        "raw_brier": round(raw_metrics["brier"], 4),
        "raw_calibration": round(raw_metrics["calibration"], 4),
        "calibrated_brier": round(cal_metrics["brier"], 4),
        "calibrated_score": round(cal_metrics["calibration"], 4),
        "pool_size": len(pool_confs),
        "pool_errors": len(pool_confs) - sum(pool_correct),
    }, cal
