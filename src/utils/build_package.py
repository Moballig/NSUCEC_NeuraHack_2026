"""Phase 9: Build standalone reproducible notebook (.ipynb), README.md, and final_package/."""

import json
import shutil
import zipfile
from pathlib import Path

from src.utils.constants import OUTPUTS_DIR, ROOT_DIR

FINAL_PKG_DIR = ROOT_DIR / "final_package"
NOTEBOOK_PATH = ROOT_DIR / "notebooks" / "scamshield_bd.ipynb"

SRC_FILES_TO_EMBED = [
    "src/__init__.py",
    "src/utils/__init__.py",
    "src/utils/constants.py",
    "src/utils/io.py",
    "src/utils/groq_client.py",
    "src/preprocessing/__init__.py",
    "src/preprocessing/audit.py",
    "src/preprocessing/normalize.py",
    "src/preprocessing/conversation.py",
    "src/preprocessing/run_preprocess.py",
    "src/features/__init__.py",
    "src/features/regex_engine.py",
    "src/features/tfidf_features.py",
    "src/features/synthetic_gen.py",
    "src/models/__init__.py",
    "src/models/task_a.py",
    "src/models/ensemble.py",
    "src/calibration/__init__.py",
    "src/calibration/calibrate.py",
    "src/validation/__init__.py",
    "src/validation/cv.py",
    "src/validation/metrics.py",
    "src/validation/validate_synthetic.py",
    "src/validation/eval_ensemble.py",
    "src/inference/__init__.py",
    "src/inference/predict.py",
    "src/inference/validate_submission.py",
]


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").split("\n")],
    }


def _build_embedded_src_cell() -> str:
    bundle = {}
    for rel in SRC_FILES_TO_EMBED:
        p = ROOT_DIR / rel
        bundle[rel] = p.read_text(encoding="utf-8") if p.exists() else ""
    payload = json.dumps(bundle, ensure_ascii=False)
    return (
        "# Self-contained module bootstrap (creates src/ modules in current working directory)\n"
        "import json, os\n"
        "from pathlib import Path\n\n"
        f"_MODULES = json.loads({payload!r})\n"
        "for _rel, _src in _MODULES.items():\n"
        "    _p = Path(_rel)\n"
        "    _p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    _p.write_text(_src, encoding='utf-8')\n"
        "print(f'Bootstrapped {len(_MODULES)} source modules.')"
    )


def build_notebook() -> Path:
    """Create standalone reproducible Jupyter notebook with Section 6 Declaration."""
    declaration = """# ScamShield BD — NSUCEC NeuraHack 2026 (Preliminary Round)

## Section 6 Declaration

1. **Environment & Libraries**:
   - Python 3.10+ (standard library only: `csv`, `json`, `re`, `unicodedata`, `math`, `random`, `collections`, `urllib.request`, `time`, `pathlib`)
   - Zero external package dependencies required to execute.

2. **External Datasets, Pretrained Models, and APIs**:
   - **External Datasets**: None. Only `sample.csv` (86 labeled rows) and synthetic training data generated without using `test.csv`.
   - **Pretrained Models / APIs**: Groq Cloud API (`https://api.groq.com/openai/v1/chat/completions`), model `qwen/qwen3.8-27b` (primary: synthetic training data generation with zero `test.csv` text in prompts; optional low-confidence test inference, `ruls.txt` §2). Fallbacks used only if the primary API errors: OpenRouter (`https://openrouter.ai/api/v1/chat/completions`, model `google/gemma-4-26b-a4b-it`) and Google Gemini (`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`, model `gemini-flash-latest`). All keys loaded from `.env` (`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`); no key is embedded in this notebook.

3. **Method & Validation Strategy**:
   - **Preprocessing**: Unicode NFKC normalization, zero-width character stripping, Cyrillic/Greek homoglyph mapping, repeated-letter collapsing (preserving digits), `|||` multi-turn conversation parsing.
   - **Task A (Label 0-5)**: Regex pattern engine with anti-pattern legitimate overrides and priority tie-breaking (`1 > 2 > 4 > 3 > 5 > 0`), ensembled with a balanced L2-regularized Sparse Multinomial Logistic Regression trained on `char_wb (2-5)` + `word (1-2)` TF-IDF and meta features over `sample.csv` + Groq synthetic data.
   - **Tasks B & C**: Rule-based technique (`T1-T6` / `NONE`) and intended-action (`0-5`) extractors conditioned on predicted label, strictly enforcing `NONE` and `0` for classes `0` and `5`.
   - **Task D (Confidence)**: Pool Adjacent Violators (PAVA) isotonic calibration with order-preserving pseudo-count smoothing, fit on 481 cross-fitted (raw confidence, correct) signals pooled from `sample.csv` out-of-fold rows and a 5-fold holdout over `sample.csv` + synthetic data (41 observed errors), clipped to `[0.05, 0.98]`. Fit performs no I/O; persistence is an explicit caller step.
   - **Validation & Compliance**: 5-fold Stratified CV on `sample.csv` (`seed=42`). No pseudo-labeling, no clustering, and no training/adaptation on `test.csv`.

4. **Random Seeds**:
   - `RANDOM_SEED = 42` across CV splits, data shuffling, and Logistic Regression SGD.
"""

    cells = [
        _md_cell(declaration),
        _code_cell(_build_embedded_src_cell()),
        _code_cell(
            """# Ensure data/raw/ links point to competition CSVs (works on Kaggle /kaggle/input or local workspace)
import os, shutil
from pathlib import Path
from src.utils.groq_client import load_dotenv

load_dotenv(Path(".env"))
print("GROQ_API_KEY loaded:", bool(os.getenv("GROQ_API_KEY")))

raw_dir = Path("data/raw")
raw_dir.mkdir(parents=True, exist_ok=True)
search_roots = [Path("nsucec-neurahack-2026-preliminary"), Path("."), Path("/kaggle/input/nsucec-neurahack-2026-preliminary")]
for fname in ["sample.csv", "test.csv", "sample_submission.csv"]:
    dst = raw_dir / fname
    if dst.exists():
        continue
    for root in search_roots:
        cand = root / fname
        if cand.exists():
            shutil.copy2(cand, dst)
            break"""
        ),
        _code_cell(
            """# Step 1: Audit and 5-fold stratified CV setup
from src.preprocessing.audit import run_audit
from src.validation.cv import run_cv_setup

audit_report = run_audit()
cv_info = run_cv_setup(n_splits=5)
print("Sample rows:", audit_report["sample"]["row_count"], "| Test rows:", audit_report["test"]["row_count"])
print("CV fold sizes:", cv_info["fold_sizes"])"""
        ),
        _code_cell(
            """# Step 2: Text normalization & conversation parsing
from src.preprocessing.run_preprocess import run_all as run_preprocessing

run_preprocessing()"""
        ),
        _code_cell(
            """# Step 3: Synthetic training data generation (Groq API, zero test.csv leakage) + merge
from src.features.synthetic_gen import generate_synthetic_dataset, SYNTHETIC_CSV
from src.validation.validate_synthetic import validate_and_merge

if not SYNTHETIC_CSV.exists():
    generate_synthetic_dataset(batches_per_class=2, per_batch=25)
merge_stats = validate_and_merge()
print("Merged train stats:", merge_stats)"""
        ),
        _code_cell(
            """# Step 4: Train TF-IDF + Sparse Multinomial LR (5-fold CV + full augmented fit) & calibrate
from src.models.task_a import train_and_evaluate_cv
from src.validation.eval_ensemble import main as eval_ensemble_and_fit_calibrator

cv_stats = train_and_evaluate_cv()
print("ML CV:", cv_stats)
ens_stats = eval_ensemble_and_fit_calibrator()
print("Ensemble OOF + Calibrator:", ens_stats)"""
        ),
        _code_cell(
            """# Step 5: Full 500K inference & submission validation (writes submission.csv to root & outputs/)
import shutil
from src.inference.predict import run_inference, SUBMISSION_PATH
from src.inference.validate_submission import validate_submission

inf_stats = run_inference(use_groq_limit=0)
print("Inference stats:", inf_stats)
ok, errs, summary = validate_submission()
print("Validation:", "PASS" if ok else "FAIL", summary)
assert ok, errs
shutil.copy2(SUBMISSION_PATH, "submission.csv")"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    return NOTEBOOK_PATH


def build_readme() -> Path:
    """Create final_package/README.md per Rulebook Section 4.2 and 6."""
    readme = """# ScamShield BD — NeuraHack 2026 Submission

## Reproducibility Instructions

1. **Prerequisites**: Python 3.10+ (uses Python standard library only; no `pip install` needed).
2. **Environment**: Place `.env` containing `GROQ_API_KEY=...` alongside `scamshield_bd.ipynb` (or in repo root).
3. **Execution**:
   - Run `scamshield_bd.ipynb` top-to-bottom (self-contained: bootstraps `src/` modules, locates competition CSVs locally or in `/kaggle/input/nsucec-neurahack-2026-preliminary`, runs full pipeline, and writes `submission.csv`).

## Approximate Runtime (CPU)
- Preprocessing 500,000 test records: ~55 seconds
- Synthetic generation via Groq API (`qwen/qwen3.8-27b`): ~3 minutes (free-tier TPM rate limit backoff)
- TF-IDF + LR training & 5-fold CV: < 2 seconds
- Full 500,000-row batch inference: ~198 seconds (~0.39 ms avg / ~0.94 ms P95 per record)

## API Usage Notes
- Primary: Groq (`https://api.groq.com/openai/v1/chat/completions`), model `qwen/qwen3.8-27b`.
- Fallbacks (only on primary failure): OpenRouter `google/gemma-4-26b-a4b-it`, Google Gemini `gemini-flash-latest` (OpenAI-compatible endpoint).
- Used strictly for generating synthetic training examples (zero `test.csv` text or predictions used).
- Keys are read from `.env` (`GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`).
- Random seed: `42`.
"""
    FINAL_PKG_DIR.mkdir(parents=True, exist_ok=True)
    readme_path = FINAL_PKG_DIR / "README.md"
    readme_path.write_text(readme, encoding="utf-8")
    return readme_path


def stage_final_package(zip_name: str | None = None) -> dict:
    """Populate final_package/ with the 4 required items and optionally build ZIP."""
    FINAL_PKG_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = build_notebook()
    readme_path = build_readme()

    sub_src = OUTPUTS_DIR / "submissions" / "submission.csv"
    sub_dst = FINAL_PKG_DIR / "submission.csv"
    if sub_src.exists():
        shutil.copy2(sub_src, sub_dst)

    env_src = ROOT_DIR / ".env"
    env_dst = FINAL_PKG_DIR / ".env"
    if env_src.exists():
        shutil.copy2(env_src, env_dst)

    nb_dst = FINAL_PKG_DIR / "scamshield_bd.ipynb"
    shutil.copy2(nb_path, nb_dst)

    items = sorted(p.name for p in FINAL_PKG_DIR.iterdir() if p.is_file() and not p.name.endswith(".zip"))
    zip_path = None
    if zip_name:
        zip_path = FINAL_PKG_DIR / zip_name
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item_name in items:
                zf.write(FINAL_PKG_DIR / item_name, arcname=item_name)

    return {"items": items, "readme": str(readme_path), "notebook": str(nb_dst), "zip": str(zip_path) if zip_path else None}


if __name__ == "__main__":
    print(stage_final_package())
