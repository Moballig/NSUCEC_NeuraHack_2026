"""Phase 1: Evaluation metrics (Macro F1, Technique F1, Brier calibration)."""

from src.utils.constants import ACTIONS, LABELS, TECHNIQUES


def _f1_binary(y_true: list[int], y_pred: list[int]) -> float | None:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    if tp == 0 and fp == 0 and fn == 0:
        return None
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def macro_f1(y_true: list[int], y_pred: list[int], classes: list[int] | None = None) -> float:
    """Compute macro F1, skipping classes absent from both truth and predictions."""
    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))
    scores = []
    for c in classes:
        t_bin = [1 if y == c else 0 for y in y_true]
        p_bin = [1 if y == c else 0 for y in y_pred]
        f1 = _f1_binary(t_bin, p_bin)
        if f1 is not None:
            scores.append(f1)
    return sum(scores) / len(scores) if scores else 0.0


def per_class_f1(y_true: list[int], y_pred: list[int], classes: list[int] | None = None) -> dict[int, float]:
    """Return F1 score per class."""
    if classes is None:
        classes = sorted(LABELS.keys())
    out = {}
    for c in classes:
        t_bin = [1 if y == c else 0 for y in y_true]
        p_bin = [1 if y == c else 0 for y in y_pred]
        f1 = _f1_binary(t_bin, p_bin)
        if f1 is not None:
            out[c] = f1
    return out


def _parse_techniques(tech_str: str) -> set[str]:
    if not tech_str or tech_str.strip() == "NONE":
        return set()
    return {t.strip() for t in tech_str.split("|") if t.strip()}


def technique_macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Compute macro-averaged F1 over T1..T6 across all rows."""
    true_sets = [_parse_techniques(s) for s in y_true]
    pred_sets = [_parse_techniques(s) for s in y_pred]
    scores = []
    for code in TECHNIQUES:
        t_bin = [1 if code in s else 0 for s in true_sets]
        p_bin = [1 if code in s else 0 for s in pred_sets]
        f1 = _f1_binary(t_bin, p_bin)
        if f1 is not None:
            scores.append(f1)
    return sum(scores) / len(scores) if scores else 0.0


def calibration_score(y_true: list[int], y_pred: list[int], confidences: list[float]) -> dict[str, float]:
    """Compute Brier score and 1 - Brier calibration score against Task A correctness."""
    n = len(y_true)
    if n == 0:
        return {"brier": 0.0, "calibration": 1.0}
    sq_err = 0.0
    for t, p, conf in zip(y_true, y_pred, confidences):
        correct = 1.0 if t == p else 0.0
        c = max(0.0, min(1.0, float(conf)))
        sq_err += (c - correct) ** 2
    brier = sq_err / n
    return {"brier": brier, "calibration": 1.0 - brier}


def evaluate_all(
    true_labels: list[int],
    pred_labels: list[int],
    true_techs: list[str],
    pred_techs: list[str],
    true_actions: list[int],
    pred_actions: list[int],
    confidences: list[float],
) -> dict[str, float]:
    """Compute Task A, B, C, D metrics and partial composite score (without hidden subsets)."""
    f_a = macro_f1(true_labels, pred_labels, classes=list(LABELS.keys()))
    f_b = technique_macro_f1(true_techs, pred_techs)
    f_c = macro_f1(true_actions, pred_actions, classes=ACTIONS)
    cal = calibration_score(true_labels, pred_labels, confidences)
    # Composite weights without hidden subsets: 0.40 A + 0.15 B + 0.10 C + 0.05 Cal = 0.70 total
    renorm_composite = (0.40 * f_a + 0.15 * f_b + 0.10 * f_c + 0.05 * cal["calibration"]) / 0.70
    return {
        "task_a_macro_f1": round(f_a, 4),
        "task_b_macro_f1": round(f_b, 4),
        "task_c_macro_f1": round(f_c, 4),
        "brier_score": round(cal["brier"], 4),
        "task_d_calibration": round(cal["calibration"], 4),
        "observable_composite": round(renorm_composite, 4),
    }
