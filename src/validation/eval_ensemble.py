"""Phase 6 & 7: Evaluate Regex+LR ensemble on CV OOF and fit PAVA calibrator."""

from src.calibration.calibrate import evaluate_calibration
from src.models.ensemble import predict_full_row
from src.utils.constants import DATA_PROCESSED_DIR, OUTPUTS_DIR
from src.utils.io import read_csv_rows
from src.validation.metrics import evaluate_all, per_class_f1


def main() -> dict:
    sample_rows = read_csv_rows(DATA_PROCESSED_DIR / "sample_clean.csv")
    oof_rows = read_csv_rows(OUTPUTS_DIR / "oof_predictions" / "task_a_lr_oof.csv")
    oof_map = {
        r["id"]: [float(r[f"p{c}"]) for c in range(6)]
        for r in oof_rows
    }

    y_true, y_pred = [], []
    t_true, t_pred = [], []
    a_true, a_pred = [], []
    raw_confs = []
    sources = {}

    for row in sample_rows:
        rid = row["id"]
        res = predict_full_row(
            row["clean_text"],
            row,
            ml_probs_override=oof_map.get(rid),
        )
        y_true.append(int(row["label"]))
        y_pred.append(res["label"])
        t_true.append(row["techniques"])
        t_pred.append(res["techniques"])
        a_true.append(int(row["action"]))
        a_pred.append(res["action"])
        raw_confs.append(res["raw_confidence"])
        sources[res["source"]] = sources.get(res["source"], 0) + 1

    cal_stats, cal = evaluate_calibration(y_true, y_pred, raw_confs)
    cal.save()  # explicit persistence: evaluation itself never writes configs/
    cal_confs = cal.transform(raw_confs)
    summary = evaluate_all(y_true, y_pred, t_true, t_pred, a_true, a_pred, cal_confs)
    summary["per_class_f1"] = {str(k): round(v, 4) for k, v in per_class_f1(y_true, y_pred).items()}
    summary["sources"] = sources
    summary["calibration"] = cal_stats
    return summary


if __name__ == "__main__":
    print("Ensemble OOF Evaluation:", main())
