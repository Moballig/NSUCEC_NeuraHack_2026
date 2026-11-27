# Progress Tracker — ScamShield BD

> Last updated: 2026-11-27 16:35 BST

## Status Legend
- 🔴 Not started
- 🟡 In progress
- 🟢 Done
- 🔵 Blocked
- ⚪ Skipped

---

## Phase 1 — Setup & Data Audit

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 1.1 | Load & inspect sample.csv | A | 🟢 | 86 rows, 0 nulls, symlinks in `data/raw/` |
| 1.2 | Class distribution + crosstab | A | 🟢 | 0:32, 1:12, 2:10, 3:11, 4:9, 5:12; 0/5 always NONE/0 |
| 1.3 | Conversation delimiter analysis | A | 🟢 | Sample: 8 multi-msg (max 5); Test: 107,248 multi-msg (max 12) |
| 1.4 | Language detection (Bangla/English/Banglish) | A | 🟢 | Sample: 57 en, 23 bn-en, 6 bn; Test: 271k en, 174k banglish, 52k mixed, 3k bn |
| 1.5 | Set up 5-fold stratified CV | F | 🟢 | `src/validation/cv.py` -> `configs/cv_folds.json` [20,19,16,16,15] |
| 1.6 | Write scoring functions (macro-F1, Brier) | F | 🟢 | `src/validation/metrics.py` (stdlib, tested) |

## Phase 2 — Text Normalization

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 2.1 | Unicode NFKC + zero-width strip | A | 🟢 | `src/preprocessing/normalize.py` |
| 2.2 | Lookalike char mapping | A | 🟢 | Cyrillic + Greek homoglyph map |
| 2.3 | Lowercase + collapse repeats + strip emoji | A | 🟢 | Collapses 3+ letters only (digits preserved) |
| 2.4 | Conversation parsing (split `\|\|\|`) | A | 🟢 | `src/preprocessing/conversation.py` (strips speaker prefixes on multi-msg) |
| 2.5 | Process sample.csv → sample_clean.csv | A | 🟢 | 86 rows processed |
| 2.6 | Process test.csv → test_clean.csv | A | 🟢 | 500K rows regenerated in 54.55s |

## Phase 3 — Regex Pattern Engine

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 3.1 | Analyze sample.csv for per-class keywords | B | 🟢 | Audited all 86 rows incl. Bangla/Banglish |
| 3.2 | Build regex patterns for class 1 (MFS/OTP) | B | 🟢 | `src/features/regex_engine.py` |
| 3.3 | Build regex patterns for class 2 (prize/lottery) | B | 🟢 | |
| 3.4 | Build regex patterns for class 3 (job/investment) | B | 🟢 | |
| 3.5 | Build regex patterns for class 4 (delivery) | B | 🟢 | |
| 3.6 | Build regex patterns for class 5 (promo spam) | B | 🟢 | |
| 3.7 | Build regex patterns for class 0 (legitimate) | B | 🟢 | `PATTERNS_LEGIT_OVERRIDE` handles OTP/scam warnings |
| 3.8 | Build technique regex (T1-T6) | B | 🟢 | Task B sample F1: 0.8921 |
| 3.9 | Build action regex (0-5) | B | 🟢 | Task C sample F1: 0.9305 |
| 3.10 | Priority-order tie-breaking logic | B | 🟢 | `1>2>4>3>5>0`, Task A sample F1: 1.0000 (0/86 errors) |

## Phase 4 — Synthetic Data (Groq)

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 4.1 | Set up Groq client + .env | B | 🟢 | `src/utils/groq_client.py` (stdlib, retry-after backoff) + `.env` |
| 4.2 | Generate synthetic examples per class | B | 🟢 | `openai/gpt-oss-120b` generated 309 rows (50-52/class), 0 test text |
| 4.3 | Validate synthetic data quality | F | 🟢 | `src/validation/validate_synthetic.py`: 309/309 kept, 0 dropped |
| 4.4 | Merge sample + synthetic → augmented train | B | 🟢 | `data/augmented/train_augmented.csv` (395 rows total) |

## Phase 5 — TF-IDF + ML Fallback

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 5.1 | TF-IDF vectorizer (char_wb 2-5 + word 1-2) | B | 🟢 | `src/features/tfidf_features.py` (stdlib, sublinear TF, L2) |
| 5.2 | Meta features extraction | B | 🟢 | `num_msgs`, `has_link`, `has_digits`, `emoji`, `noise`, `bn_ratio`, keywords |
| 5.3 | LogisticRegression baseline | C | 🟢 | `src/models/task_a.py` (`SparseMultinomialLR`, balanced weights) |
| 5.4 | OOF evaluation + per-class F1 | F | 🟢 | Pure ML 5-fold OOF macro-F1: `0.7834` |
| 5.5 | Error analysis + confusion matrix | F | 🟢 | Class 5 weakest (`0.6087`), covered well by regex promo patterns |

## Phase 6 — Ensemble (Regex + ML + Groq)

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 6.1 | Combine regex scores + ML probs | C | 🟢 | `src/models/ensemble.py` OOF macro-F1: `0.9907` |
| 6.2 | Groq API for low-confidence records | C | 🟢 | `groq_classify_batch` wired (`ruls.txt` compliant; optional `use_groq_limit`) |
| 6.3 | Final ensemble weights | C | 🟢 | Regex strong >=2 / legit override, ML override >=0.80, priority tie-break |

## Phase 7 — Tasks B, C, D

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 7.1 | Task B: technique from label + regex | D | 🟢 | Sample macro-F1: `0.9393` (classes 0/5 forced `NONE`) |
| 7.2 | Task C: action from label + regex | D | 🟢 | Sample macro-F1: `1.0000` (classes 0/5 forced `0`) |
| 7.3 | Task D: confidence calibration | E | 🟢 | `src/calibration/calibrate.py` PAVA isotonic (`1-Brier`: `0.9899`) |

## Phase 8 — Inference

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 8.1 | Batch predict 500K test rows | G | 🟢 | `src/inference/predict.py`: 500K rows in `197.55s` (`2531.0 rec/s`) |
| 8.2 | Write submission.csv | G | 🟢 | `outputs/submissions/submission.csv` (11 MB) |
| 8.3 | Validate submission format | G | 🟢 | `src/inference/validate_submission.py`: PASS (500K rows) |
| 8.4 | Log inference timing (avg, P95) | G | 🟢 | `outputs/logs/inference_timing.json`: avg `0.3858 ms`, P95 `0.9407 ms` |

## Phase 9 — Packaging

| Step | Description | Owner | Status | Notes |
|------|-------------|-------|--------|-------|
| 9.1 | Build final notebook (.ipynb) | H | 🟢 | Standalone `notebooks/scamshield_bd.ipynb` (106 KB) with Section 6 Declaration |
| 9.2 | Write README.md | H | 🟢 | `final_package/README.md` |
| 9.3 | Prepare .env file | H | 🟢 | Copied to `final_package/.env` |
| 9.4 | Create ZIP package | H | 🟡 | All 4 items staged in `final_package/`; awaiting team name/code for ZIP |
| 9.5 | Verify ZIP has exactly 4 items | H | 🟢 | `['.env', 'README.md', 'scamshield_bd.ipynb', 'submission.csv']` |

---

## Current Focus
> **Next action:** Upload `outputs/submissions/submission.csv` to Kaggle, provide `<TeamName>_<TeamCode>` to generate the final ZIP (`NeuraHack2026_<TeamName>_<TeamCode>.zip`).

## Issues & Blockers
| Issue | Severity | Status |
|-------|----------|--------|
| System Python 3.12.3 lacks `pip`, `pandas`, `scikit-learn`, `groq` | Medium | Open — Phase 1 used stdlib; Phase 4/5 need venv/pip or pure-stdlib/HTTP client |
| Test set has 21.4% multi-message & 10.4% mixed-script vs sample's 9.3% & 0% | High | Open — regex & normalization must handle Bangla+English+Banglish & 12-msg convs |

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Regex-first approach | 500K rows too many for API calls. Regex is instant. |
| Groq API (not OpenAI) | User preference. Fast, free tier available. |
| No transformers | CPU-only, speed matters, 86 samples too few to fine-tune |
| Priority: 1>2>4>3>5>0 | From dataset description labeling guide |

## Metrics (fill as we go)
| Metric | Value | Date |
|--------|-------|------|
| OOF macro-F1 (Task A) | `0.9907` (ensemble) / `0.7834` (ML only) | 2026-11-27 |
| OOF technique F1 (Task B) | `0.9393` | 2026-11-27 |
| OOF action F1 (Task C) | `1.0000` | 2026-11-27 |
| Calibration (1 − Brier) | `0.9899` (Brier `0.0101`) | 2026-11-27 |
| Inference time avg | `0.3858 ms/record` (`2531.0 rec/s`) | 2026-11-27 |
| Inference time P95 | `0.9407 ms/record` | 2026-11-27 |
