"""Phase 6: Ensemble combining Regex Engine + TF-IDF LR + optional Groq direct inference."""

import json

from src.features.regex_engine import predict_action, predict_techniques, score_task_a
from src.features.tfidf_features import TfidfVectorizerLite, extract_meta_features
from src.models.task_a import SparseMultinomialLR
from src.utils.constants import CONFIGS_DIR, PRIORITY_ORDER
from src.utils.groq_client import chat_completion


def combine_regex_and_ml(
    clean_text: str,
    meta_row: dict,
    vec: TfidfVectorizerLite | None = None,
    clf: SparseMultinomialLR | None = None,
    ml_probs_override: list[float] | None = None,
) -> tuple[int, float, str]:
    """Return (pred_label, raw_confidence, source_tag) combining regex and ML."""
    noise_ratio = float(meta_row.get("noise_ratio", 0.0) or 0.0)
    r_label, r_scores, r_conf = score_task_a(clean_text, noise_ratio=noise_ratio)
    max_scam_hits = max(r_scores[c] for c in (1, 2, 3, 4, 5))
    legit_hits = r_scores[0]

    # Compute ML probabilities (or use OOF override during CV)
    if ml_probs_override is not None:
        ml_probs = ml_probs_override
    elif vec is not None and clf is not None:
        xi = vec.transform_row(clean_text, extract_meta_features(meta_row))
        ml_probs = clf.predict_proba_row(xi)
    else:
        ml_probs = [1.0 / 6.0] * 6

    ml_label = max(range(6), key=lambda c: ml_probs[c])
    ml_conf = ml_probs[ml_label]

    # Strong regex legit override or strong multi-hit scam regex
    if legit_hits > 0 or max_scam_hits >= 2:
        # Blend confidence with ML agreement
        agree_boost = 0.04 if ml_label == r_label else -0.05
        return r_label, max(0.05, min(0.98, r_conf + agree_boost)), "regex_strong"

    # Single regex hit: trust regex unless ML strongly disagrees
    if max_scam_hits == 1:
        if ml_label != r_label and ml_conf >= 0.80:
            return ml_label, ml_conf, "ml_override"
        blended = 0.65 * r_conf + 0.35 * ml_probs[r_label]
        return r_label, round(blended, 4), "regex_single"

    # Zero regex hits (e.g. unseen phrasings or benign chatter): rely on ML
    # Apply priority tie-break if top-2 ML probabilities are very close (< 0.08)
    sorted_probs = sorted(ml_probs, reverse=True)
    if len(sorted_probs) >= 2 and (sorted_probs[0] - sorted_probs[1]) < 0.08:
        top_prob = sorted_probs[0]
        close = [c for c in range(6) if (top_prob - ml_probs[c]) < 0.08]
        for c in PRIORITY_ORDER:
            if c in close:
                return c, round(ml_probs[c], 4), "ml_priority"

    return ml_label, round(ml_conf, 4), "ml_zero_regex"


def groq_classify_batch(records: list[dict[str, str]], model: str = "openai/gpt-oss-20b") -> dict[str, dict]:
    """Direct programmatic LLM inference on low-confidence test records (ruls.txt Section 2)."""
    if not records:
        return {}
    prompt_items = [{"id": r["id"], "text": r["text"][:500]} for r in records]
    prompt = (
        "Classify each Bangladesh SMS/chat record into label 0-5:\n"
        "0=Legitimate (incl. genuine OTP/delivery/bill notices & scam warnings), "
        "1=MFS/OTP scam (priority 1), 2=Prize/lottery (priority 2), "
        "4=Delivery phishing (priority 3), 3=Fake job/investment (priority 4), 5=Promotional spam.\n"
        "Return strict JSON: {\"predictions\": [{\"id\": str, \"label\": int, \"confidence\": float}]}\n"
        f"Records:\n{json.dumps(prompt_items, ensure_ascii=False)}"
    )
    raw = chat_completion(
        messages=[
            {"role": "system", "content": "Return strict JSON predictions only."},
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=0.0,
        max_tokens=2048,
        json_mode=True,
    )
    data = json.loads(raw)
    out = {}
    for item in data.get("predictions", []):
        rid = str(item.get("id", ""))
        lbl = int(item.get("label", 0))
        if lbl not in range(6):
            lbl = 0
        conf = max(0.05, min(0.98, float(item.get("confidence", 0.7))))
        out[rid] = {"label": lbl, "confidence": conf}
    return out


def load_ml_artifacts() -> tuple[TfidfVectorizerLite, SparseMultinomialLR]:
    """Load saved TF-IDF vectorizer and Task A LR model from configs/."""
    vec = TfidfVectorizerLite.load(CONFIGS_DIR / "tfidf_vectorizer.json")
    clf = SparseMultinomialLR.load(CONFIGS_DIR / "task_a_lr.json")
    return vec, clf


def predict_full_row(
    clean_text: str,
    meta_row: dict,
    vec: TfidfVectorizerLite | None = None,
    clf: SparseMultinomialLR | None = None,
    ml_probs_override: list[float] | None = None,
) -> dict:
    """Predict label, techniques, action, and raw confidence for one preprocessed row."""
    label, raw_conf, source = combine_regex_and_ml(
        clean_text, meta_row, vec=vec, clf=clf, ml_probs_override=ml_probs_override
    )
    techniques = predict_techniques(clean_text, label)
    action = predict_action(clean_text, label)
    return {
        "label": label,
        "techniques": techniques,
        "action": action,
        "raw_confidence": raw_conf,
        "source": source,
    }
