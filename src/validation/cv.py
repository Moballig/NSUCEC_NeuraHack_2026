"""Phase 1: 5-fold stratified CV splitter on sample.csv."""

import random
from collections import defaultdict

from src.utils.constants import CONFIGS_DIR, RANDOM_SEED, SAMPLE_CSV
from src.utils.io import read_csv_rows, write_json


def make_stratified_folds(rows: list[dict[str, str]], n_splits: int = 5, seed: int = RANDOM_SEED) -> dict:
    """Assign each row index and id to a stratified fold (0..n_splits-1)."""
    rng = random.Random(seed)
    by_label: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_label[int(row["label"])].append((idx, row["id"]))

    folds: list[list[int]] = [[] for _ in range(n_splits)]
    fold_ids: list[list[str]] = [[] for _ in range(n_splits)]
    row_to_fold: dict[str, int] = {}

    for label in sorted(by_label):
        items = list(by_label[label])
        rng.shuffle(items)
        for pos, (idx, rec_id) in enumerate(items):
            fold = pos % n_splits
            folds[fold].append(idx)
            fold_ids[fold].append(rec_id)
            row_to_fold[rec_id] = fold

    for f in range(n_splits):
        folds[f].sort()

    return {
        "n_splits": n_splits,
        "seed": seed,
        "total_rows": len(rows),
        "fold_sizes": [len(f) for f in folds],
        "folds_by_index": folds,
        "folds_by_id": fold_ids,
        "id_to_fold": row_to_fold,
    }


def run_cv_setup(n_splits: int = 5) -> dict:
    """Generate and save CV fold assignments to configs/cv_folds.json."""
    rows = read_csv_rows(SAMPLE_CSV)
    cv_data = make_stratified_folds(rows, n_splits=n_splits, seed=RANDOM_SEED)
    write_json(CONFIGS_DIR / "cv_folds.json", cv_data)
    return cv_data


if __name__ == "__main__":
    res = run_cv_setup()
    print(f"Created {res['n_splits']}-fold stratified CV for {res['total_rows']} rows | Sizes: {res['fold_sizes']}")
