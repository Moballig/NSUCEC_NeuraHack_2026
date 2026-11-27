"""Phase 5.3-5.5: Pure-Python Multinomial Logistic Regression + 5-fold CV on Task A."""

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

from src.features.tfidf_features import TfidfVectorizerLite, extract_meta_features
from src.preprocessing.conversation import parse_conversation
from src.preprocessing.normalize import normalize_text
from src.utils.constants import CONFIGS_DIR, DATA_PROCESSED_DIR, OUTPUTS_DIR, RANDOM_SEED, ROOT_DIR, SAMPLE_CSV
from src.utils.io import read_csv_rows, read_json
from src.validation.metrics import macro_f1, per_class_f1

AUGMENTED_CSV = ROOT_DIR / "data" / "augmented" / "train_augmented.csv"
SYNTHETIC_CSV = ROOT_DIR / "data" / "synthetic" / "synthetic_train.csv"


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


class SparseMultinomialLR:
    """L2-regularized multinomial logistic regression trained with balanced class weights."""

    def __init__(self, n_classes: int = 6, lr: float = 0.25, l2: float = 1e-4, epochs: int = 25, seed: int = RANDOM_SEED) -> None:
        self.n_classes = n_classes
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.seed = seed
        self.weights: list[dict[str, float]] = [{} for _ in range(n_classes)]
        self.bias: list[float] = [0.0] * n_classes

    def fit(self, X: list[dict[str, float]], y: list[int]) -> "SparseMultinomialLR":
        counts = Counter(y)
        total = len(y)
        class_weight = {
            c: (total / (self.n_classes * counts[c])) if counts[c] > 0 else 1.0
            for c in range(self.n_classes)
        }
        rng = random.Random(self.seed)
        indices = list(range(len(X)))
        step = 0

        for epoch in range(self.epochs):
            rng.shuffle(indices)
            lr_t = self.lr / (1.0 + 0.05 * epoch)
            for idx in indices:
                step += 1
                xi = X[idx]
                yi = y[idx]
                cw = class_weight[yi]
                probs = self.predict_proba_row(xi)

                for c in range(self.n_classes):
                    grad = (probs[c] - (1.0 if c == yi else 0.0)) * cw
                    self.bias[c] -= lr_t * grad
                    wc = self.weights[c]
                    for feat, val in xi.items():
                        old = wc.get(feat, 0.0)
                        wc[feat] = old - lr_t * (grad * val + self.l2 * old)
        return self

    def predict_proba_row(self, xi: dict[str, float]) -> list[float]:
        logits = []
        for c in range(self.n_classes):
            wc = self.weights[c]
            s = self.bias[c]
            for feat, val in xi.items():
                w = wc.get(feat)
                if w:
                    s += w * val
            logits.append(s)
        return _softmax(logits)

    def predict_row(self, xi: dict[str, float]) -> tuple[int, list[float]]:
        probs = self.predict_proba_row(xi)
        best = max(range(self.n_classes), key=lambda c: probs[c])
        return best, probs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "n_classes": self.n_classes,
                    "bias": self.bias,
                    "weights": self.weights,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> "SparseMultinomialLR":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        obj = cls(n_classes=d["n_classes"])
        obj.bias = d["bias"]
        obj.weights = d["weights"]
        return obj


def _preprocess_row(row: dict[str, str]) -> dict:
    joined, last_msg, n_msgs = parse_conversation(row.get("text", ""))
    clean, meta = normalize_text(joined)
    return {
        "id": row["id"],
        "clean_text": clean,
        "last_message": last_msg,
        "num_messages": n_msgs,
        **meta,
        "label": int(row["label"]),
    }


def train_and_evaluate_cv() -> dict:
    """Run 5-fold CV on sample.csv (training each fold on sample_train + synthetic), then fit full model."""
    sample_raw = read_csv_rows(SAMPLE_CSV)
    sample_proc = [_preprocess_row(r) for r in sample_raw]
    synth_proc = [_preprocess_row(r) for r in read_csv_rows(SYNTHETIC_CSV)] if SYNTHETIC_CSV.exists() else []

    cv = read_json(CONFIGS_DIR / "cv_folds.json")
    oof_preds = [0] * len(sample_proc)
    oof_probs: list[list[float]] = [[0.0] * 6 for _ in range(len(sample_proc))]
    y_true = [r["label"] for r in sample_proc]

    for fold_idx, val_indices in enumerate(cv["folds_by_index"]):
        val_set = set(val_indices)
        train_rows = [r for i, r in enumerate(sample_proc) if i not in val_set] + synth_proc
        val_rows = [sample_proc[i] for i in val_indices]

        vec = TfidfVectorizerLite(max_features=30000, min_df=2).fit([r["clean_text"] for r in train_rows])
        X_train = [vec.transform_row(r["clean_text"], extract_meta_features(r)) for r in train_rows]
        y_train = [r["label"] for r in train_rows]

        clf = SparseMultinomialLR(lr=0.3, l2=1e-4, epochs=30, seed=RANDOM_SEED + fold_idx).fit(X_train, y_train)

        for idx, r in zip(val_indices, val_rows):
            xi = vec.transform_row(r["clean_text"], extract_meta_features(r))
            pred, probs = clf.predict_row(xi)
            oof_preds[idx] = pred
            oof_probs[idx] = probs

    cv_f1 = macro_f1(y_true, oof_preds, classes=list(range(6)))
    pc_f1 = per_class_f1(y_true, oof_preds)

    # Save OOF predictions
    oof_path = OUTPUTS_DIR / "oof_predictions" / "task_a_lr_oof.csv"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    with open(oof_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "true_label", "pred_label", "p0", "p1", "p2", "p3", "p4", "p5"])
        for r, pred, probs in zip(sample_proc, oof_preds, oof_probs):
            writer.writerow([r["id"], r["label"], pred, *[round(p, 5) for p in probs]])

    # Train final model on full augmented data (sample + synthetic)
    full_rows = sample_proc + synth_proc
    full_vec = TfidfVectorizerLite(max_features=30000, min_df=2).fit([r["clean_text"] for r in full_rows])
    X_full = [full_vec.transform_row(r["clean_text"], extract_meta_features(r)) for r in full_rows]
    y_full = [r["label"] for r in full_rows]
    full_clf = SparseMultinomialLR(lr=0.3, l2=1e-4, epochs=30, seed=RANDOM_SEED).fit(X_full, y_full)

    full_vec.save(CONFIGS_DIR / "tfidf_vectorizer.json")
    full_clf.save(CONFIGS_DIR / "task_a_lr.json")

    return {
        "sample_rows": len(sample_proc),
        "synthetic_rows": len(synth_proc),
        "oof_macro_f1": round(cv_f1, 4),
        "per_class_f1": {str(k): round(v, 4) for k, v in pc_f1.items()},
    }


if __name__ == "__main__":
    res = train_and_evaluate_cv()
    print("Task A TF-IDF + LR CV:", res)
