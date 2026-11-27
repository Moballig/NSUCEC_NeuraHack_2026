# ScamShield BD — NeuraHack 2026 Submission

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
