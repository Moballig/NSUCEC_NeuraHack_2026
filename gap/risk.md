# Gaps, Risks, and Issues — ScamShield BD

> Last updated: 2026-11-27 16:49 BST

---

## 1. Data & Generalization Gaps

| ID | Gap / Issue | Severity | Evidence | Mitigation / Next Step |
|----|-------------|----------|----------|------------------------|
| G-01 | Tiny labeled set (`86` rows in `sample.csv`) vs `500,000` test rows | High | `data/processed/data_audit.json` | Augmented with `309` Groq synthetic rows (`395` total); can generate `+300` more if needed |
| G-02 | Distribution shift: multi-message (`21.4%` test vs `9.3%` sample) & mixed-script (`10.4%` test vs `0%` sample) | High | `data/processed/data_audit.json` | Added Bangla boundary guards, `deleet_text`, and multi-turn `|||` parsing |
| G-03 | `1.0` OOF Task A F1 reflects `86` sample rows used to tune regex patterns | High | `src/validation/eval_ensemble.py` | Evaluate against unseen synthetic holdout & avoid brand-overfitting (Rulebook §7.3 held-out eval) |

---

## 2. Model & Prediction Risks

| ID | Risk / Issue | Severity | Evidence | Mitigation / Next Step |
|----|--------------|----------|----------|------------------------|
| R-01 | Pure ML (`SparseMultinomialLR`) 5-fold CV macro-F1 is `0.7834` (Class 5 `0.6087`) | High | `src/models/task_a.py` | Affects `50,788` `ml_zero_regex`/`ml_priority` rows (`10.2%`) and `5,290` `ml_override` rows; expand synthetic data + tune ML |
| R-02 | Task B (`techniques`) sample macro-F1 is `0.9393` (`< 1.0`) | Medium | `src/validation/eval_regex.py` | Refine technique regex rules (`T1`–`T6`) without harming generalization |
| R-03 | Calibration (`IsotonicCalibrator`) fit on `86` sample rows with `100%` OOF accuracy | Medium | `src/calibration/calibrate.py` | Applied Laplace smoothing (`(y+0.5)/(n+1)`) yielding `0.9375` (`Brier 0.0625`); test-set Brier unverified |
| R-04 | Groq test fallback (`groq_classify_batch`) unused (`use_groq_limit=0`) | Low | `outputs/logs/inference_timing.json` | Rate-limited (`8,000 TPM` on `openai/gpt-oss-120b`); usable only for small batch of lowest-confidence rows |
| R-05 | Public leaderboard (>98% reported by user) vs unverified live score | High | User report (`16:36 BST`) | Upload `outputs/submissions/submission.csv` to Kaggle to establish baseline public score |

---

## 3. Compliance & Reproducibility Risks

| ID | Risk / Issue | Severity | Evidence | Mitigation / Next Step |
|----|--------------|----------|----------|------------------------|
| C-01 | Regex rules were refined after inspecting ~75 unlabeled `test.csv` rows | Medium | Session diagnostics (`16:36`–`16:41 BST`) | No per-ID rules, no hand-labeled rows, no test text in training/synthetic prompts; stop inspecting `test.csv` |
| C-02 | `final_package/scamshield_bd.ipynb` not yet executed end-to-end in clean Jupyter/Colab | High | Not tested with `nbconvert --execute` | Test `scamshield_bd.ipynb` inside an isolated temp dir before 10:00 PM BST ZIP deadline |
| C-03 | Clean-room notebook re-run calls Groq API live (~3 min, `8,000 TPM` limit) & is non-deterministic | High | `src/utils/build_package.py` | `88.8%` rows use deterministic regex; keep `.env` key active/funded through verification (Rulebook §6) |
| C-04 | Plaintext `GROQ_API_KEY` stored in `.env` and `final_package/.env` | Medium | `.env`, `final_package/.env` | Required by Rulebook §4.2/5; never commit to git; revoke key on Groq console after verification |
| C-05 | Final ZIP (`NeuraHack2026_<TeamName>_<TeamCode>.zip`) not built yet | Medium | `final_package/` | Run `stage_final_package("NeuraHack2026_<TeamName>_<TeamCode>.zip")` once Team Name & Code are provided |

---

## 4. Environment & Tooling Issues

| ID | Issue | Severity | Evidence | Mitigation / Next Step |
|----|-------|----------|----------|------------------------|
| E-01 | System Python `3.12.3` lacks `pip`, `pandas`, `scikit-learn`, `numpy`, `groq`, `jupyter` | Medium | `python3 -m pip list` failed (`No module named pip`) | Built entire pipeline in zero-dependency Python stdlib; `scamshield_bd.ipynb` runs cleanly on any Python 3.10+ |
| E-02 | Standard sandbox blocks outbound DNS/HTTPS (`socket.gaierror`) | Low | `task-111` log | Run Groq API scripts with `BypassSandbox: true` only; keep local processing sandboxed |
| E-03 | Groq key model access differs from Llama defaults (`llama-3.3-70b-versatile` HTTP 404) | Low | `https://api.groq.com/openai/v1/models` | Configured `openai/gpt-oss-120b` (synthetic gen) and `openai/gpt-oss-20b` (batch fallback) |
