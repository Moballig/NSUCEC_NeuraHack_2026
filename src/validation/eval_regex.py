"""Evaluate Phase 2 + Phase 3 regex engine on sample_clean.csv."""

from src.features.regex_engine import predict_record
from src.utils.constants import DATA_PROCESSED_DIR
from src.utils.io import read_csv_rows
from src.validation.metrics import evaluate_all, per_class_f1


def main() -> None:
    rows = read_csv_rows(DATA_PROCESSED_DIR / "sample_clean.csv")
    y_true, y_pred = [], []
    t_true, t_pred = [], []
    a_true, a_pred = [], []
    confs = []
    errors = []

    for row in rows:
        res = predict_record(row["clean_text"], noise_ratio=float(row["noise_ratio"]))
        tl = int(row["label"])
        ta = int(row["action"])
        tt = row["techniques"]

        y_true.append(tl)
        y_pred.append(res["label"])
        t_true.append(tt)
        t_pred.append(res["techniques"])
        a_true.append(ta)
        a_pred.append(res["action"])
        confs.append(res["confidence"])

        if tl != res["label"]:
            errors.append((row["id"], tl, res["label"], res["scores"], row["clean_text"][:90]))

    summary = evaluate_all(y_true, y_pred, t_true, t_pred, a_true, a_pred, confs)
    pcf1 = per_class_f1(y_true, y_pred)
    print("Regex Baseline on sample_clean.csv (86 rows):")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("Per-class F1:", {k: round(v, 4) for k, v in pcf1.items()})
    print(f"Task A misclassified ({len(errors)}/{len(rows)}):")
    for e in errors:
        print(" ", e)


if __name__ == "__main__":
    main()
