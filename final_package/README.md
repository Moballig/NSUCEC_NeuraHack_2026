# ScamShield BD — NeuraHack 2026 Submission

## Reproducibility Instructions

1. **Prerequisites**: Python 3.10+ (uses Python standard library only; no `pip install` needed).
2. **Environment**: Place `.env` containing `GROQ_API_KEY=...` alongside `scamshield_bd.ipynb` (or in repo root).
3. **Execution**:
   - Run `scamshield_bd.ipynb` top-to-bottom (self-contained: bootstraps `src/` modules, locates competition CSVs locally or in `/kaggle/input/nsucec-neurahack-2026-preliminary`, runs full pipeline, and writes `submission.csv`).

## Approximate Runtime (CPU)
- Preprocessing 500,000 test records: ~55 seconds
- Synthetic generation via Groq API (`openai/gpt-oss-120b`): ~3 minutes (free-tier TPM rate limit backoff)
- TF-IDF + LR training & 5-fold CV: < 2 seconds
- Full 500,000-row batch inference: ~198 seconds (~0.39 ms avg / ~0.94 ms P95 per record)

## API Usage Notes
- Provider: Groq (`https://api.groq.com/openai/v1/chat/completions`), model `openai/gpt-oss-120b`.
- Used strictly for generating synthetic training examples (zero `test.csv` text or predictions used).
- Random seed: `42`.
