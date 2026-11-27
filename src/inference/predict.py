"""Phase 8.1 & 8.4: Batch prediction on 500K test_clean.csv with timing logs."""

import csv
import time
from collections import Counter
from pathlib import Path

from src.calibration.calibrate import IsotonicCalibrator
from src.features.regex_engine import predict_action, predict_techniques, score_task_a
from src.features.tfidf_features import extract_meta_features
from src.models.ensemble import groq_classify_batch, load_ml_artifacts
from src.utils.constants import DATA_PROCESSED_DIR, OUTPUTS_DIR, PRIORITY_ORDER
from src.utils.io import write_json

SUBMISSION_PATH = OUTPUTS_DIR / "submissions" / "submission.csv"
TIMING_LOG_PATH = OUTPUTS_DIR / "logs" / "inference_timing.json"


def run_inference(
    test_clean_path: Path | None = None,
    out_path: Path | None = None,
    use_groq_limit: int = 0,
) -> dict:
    """Predict all rows in test_clean.csv and write submission.csv + timing log."""
    src = test_clean_path or (DATA_PROCESSED_DIR / "test_clean.csv")
    dst = out_path or SUBMISSION_PATH
    dst.parent.mkdir(parents=True, exist_ok=True)

    vec, clf = load_ml_artifacts()
    cal = IsotonicCalibrator.load()

    t_start = time.perf_counter()
    latencies_ms: list[float] = []
    label_dist: Counter[int] = Counter()
    source_dist: Counter[str] = Counter()
    low_conf_candidates: list[dict[str, str]] = []
    rows_out: list[list] = []

    with open(src, "r", encoding="utf-8", newline="") as f, open(dst, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(f)
        writer = csv.writer(fout)
        writer.writerow(["id", "label", "techniques", "action", "confidence"])

        # Fast path when no Groq batching is requested: stream directly without holding 500K rows in RAM
        fast_stream = use_groq_limit <= 0
        # Build single-lookup weight table for ~4x faster dot product
        w_table: dict[str, tuple[float, float, float, float, float, float]] = {}
        all_feats = set()
        for wc in clf.weights:
            all_feats.update(wc.keys())
        w0, w1, w2, w3, w4, w5 = clf.weights
        for feat in all_feats:
            w_table[feat] = (
                w0.get(feat, 0.0),
                w1.get(feat, 0.0),
                w2.get(feat, 0.0),
                w3.get(feat, 0.0),
                w4.get(feat, 0.0),
                w5.get(feat, 0.0),
            )
        b0, b1, b2, b3, b4, b5 = clf.bias

        for row in reader:
            t0 = time.perf_counter()
            clean_text = row["clean_text"]
            noise_ratio = float(row["noise_ratio"])

            r_label, r_scores, r_conf = score_task_a(clean_text, noise_ratio=noise_ratio)
            max_scam_hits = max(r_scores[c] for c in (1, 2, 3, 4, 5))
            legit_hits = r_scores[0]

            if legit_hits > 0 or max_scam_hits >= 2:
                label = r_label
                raw_conf = r_conf
                source = "regex_strong"
            else:
                xi = vec.transform_row(clean_text, extract_meta_features(row))
                s0, s1, s2, s3, s4, s5 = b0, b1, b2, b3, b4, b5
                for feat, val in xi.items():
                    wt = w_table.get(feat)
                    if wt is not None:
                        s0 += wt[0] * val
                        s1 += wt[1] * val
                        s2 += wt[2] * val
                        s3 += wt[3] * val
                        s4 += wt[4] * val
                        s5 += wt[5] * val
                logits = [s0, s1, s2, s3, s4, s5]
                mlog = max(logits)
                import math
                exps = [math.exp(x - mlog) for x in logits]
                sexp = sum(exps)
                ml_probs = [e / sexp for e in exps]

                ml_label = max(range(6), key=lambda c: ml_probs[c])
                ml_conf = ml_probs[ml_label]

                if max_scam_hits == 1:
                    if ml_label != r_label and ml_conf >= 0.80:
                        label = ml_label
                        raw_conf = ml_conf
                        source = "ml_override"
                    else:
                        label = r_label
                        raw_conf = 0.65 * r_conf + 0.35 * ml_probs[r_label]
                        source = "regex_single"
                else:
                    sorted_probs = sorted(ml_probs, reverse=True)
                    if (sorted_probs[0] - sorted_probs[1]) < 0.08:
                        top_p = sorted_probs[0]
                        close = [c for c in range(6) if (top_p - ml_probs[c]) < 0.08]
                        label = next(c for c in PRIORITY_ORDER if c in close)
                        raw_conf = ml_probs[label]
                        source = "ml_priority"
                    else:
                        label = ml_label
                        raw_conf = ml_conf
                        source = "ml_zero_regex"

            techniques = predict_techniques(clean_text, label)
            action = predict_action(clean_text, label)
            conf = cal.transform_one(raw_conf)

            if fast_stream:
                writer.writerow([row["id"], label, techniques, action, conf])
            else:
                if source in ("ml_zero_regex", "ml_priority") and raw_conf < 0.50:
                    if len(low_conf_candidates) < use_groq_limit:
                        low_conf_candidates.append({"idx": len(rows_out), "id": row["id"], "text": clean_text})
                rows_out.append([row["id"], label, techniques, action, conf, clean_text])

            label_dist[label] += 1
            source_dist[source] += 1
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Optional programmatic Groq fallback on lowest-confidence rows (ruls.txt Section 2)
        groq_used = 0
        if not fast_stream:
            if low_conf_candidates:
                for i in range(0, len(low_conf_candidates), 20):
                    batch = low_conf_candidates[i : i + 20]
                    try:
                        preds = groq_classify_batch(batch)
                    except Exception:
                        continue
                    for item in batch:
                        p = preds.get(item["id"])
                        if not p:
                            continue
                        idx = item["idx"]
                        old_lbl = rows_out[idx][1]
                        new_lbl = p["label"]
                        ctext = rows_out[idx][5]
                        if new_lbl != old_lbl:
                            label_dist[old_lbl] -= 1
                            label_dist[new_lbl] += 1
                        rows_out[idx][1] = new_lbl
                        rows_out[idx][2] = predict_techniques(ctext, new_lbl)
                        rows_out[idx][3] = predict_action(ctext, new_lbl)
                        rows_out[idx][4] = cal.transform_one(p["confidence"])
                        groq_used += 1
            for r in rows_out:
                writer.writerow(r[:5])

    total_sec = time.perf_counter() - t_start
    latencies_ms.sort()
    n = len(latencies_ms)
    avg_ms = sum(latencies_ms) / n if n else 0.0
    p95_ms = latencies_ms[int(0.95 * (n - 1))] if n else 0.0

    timing_info = {
        "rows": n,
        "total_seconds": round(total_sec, 2),
        "avg_ms_per_record": round(avg_ms, 4),
        "p95_ms_per_record": round(p95_ms, 4),
        "records_per_sec": round(n / total_sec, 1) if total_sec > 0 else 0.0,
        "groq_fallback_rows": groq_used,
        "label_distribution": {str(k): label_dist[k] for k in sorted(label_dist)},
        "source_distribution": dict(source_dist),
    }
    write_json(TIMING_LOG_PATH, timing_info)
    return timing_info


if __name__ == "__main__":
    stats = run_inference(use_groq_limit=0)
    print("Inference complete:", stats)
