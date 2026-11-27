# Agent Coordination — ScamShield BD

## Agent Roles

| Agent | Role | Owns | Status |
|-------|------|------|--------|
| **A** | Preprocessor | `src/preprocessing/` | 🟢 Phases 1-2 done |
| **B** | Feature Engineer + Synthetic Gen | `src/features/`, `data/synthetic/` | 🟢 Phases 3-5 done |
| **C** | Task A Model Builder | `src/models/` | 🟢 Phases 5-6 done |
| **D** | Task B/C Head Builder | `src/tasks/` | 🟢 Phase 7 done (`regex_engine` + rules) |
| **E** | Calibrator (Task D) | `src/calibration/` | 🟢 Phase 7 done (`IsotonicCalibrator`) |
| **F** | Validator + Error Analysis | `src/validation/` | 🟢 Phases 1, 4, 5, 6 done |
| **G** | Inference Runner | `src/inference/` | 🟢 Phase 8 done (`submission.csv` PASS) |
| **H** | Packager (ZIP + notebook) | `final_package/`, `notebooks/` | 🟢 Phase 9 staged (4/4 items ready) |

## Dependency Chain
```
A (preprocess) → B (features) → C (model) → D (tasks B/C) + E (calibration) → G (inference) → H (package)
                                           → F (validation, feeds errors back to C)
```

## Parallel Work Allowed
- A + F can start together (Phase 1)
- A + B can overlap (preprocessing + synthetic gen)
- D + E run parallel after C is done
- H starts only after G produces submission.csv

## Shared Resources
- `src/utils/constants.py` — label maps, technique codes, regex patterns
- `src/utils/io.py` — CSV read/write helpers
- `configs/` — hyperparams, thresholds, fold indices

## Communication Protocol
1. Agent finishes step → update `context.md` status
2. Agent blocked → note blocker in `context.md`
3. Agent finds error → add to `context.md` issues section
4. All agents read `CLAUDE.md` before starting

## Groq API Usage
- Model: `openai/gpt-oss-120b` (primary) / `openai/gpt-oss-20b` (fast)
- Use for: synthetic data generation, direct test inference on ambiguous records
- Rate limit: respect Groq free tier limits (30 req/min, 14.4K tokens/min)
- All calls via `src/utils/groq_client.py`
- Key from `.env` file via `python-dotenv`

## Regex-First Strategy
Primary classification uses regex pattern matching:
1. Build keyword/pattern lists per class from sample.csv analysis
2. Score each record against all pattern sets
3. Apply priority order for ties: 1 > 2 > 4 > 3 > 5 > 0
4. Use Groq API only for low-confidence / ambiguous records
5. TF-IDF + LR as fallback ensemble weight

This keeps inference fast (500K records) and avoids API rate limits on full test set.
