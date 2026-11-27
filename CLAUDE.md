# ScamShield BD — Project Memory

## What This Is
NeuraHack 2026 preliminary round. Classify 500K SMS/chat messages into 6 scam categories + identify techniques, intended actions, and confidence.

## Stack
- **API:** Groq (fast inference, free tier)
- **Core approach:** Regex pattern matching + rule-based classification
- **Fallback:** TF-IDF + LogisticRegression for ambiguous cases
- **Language:** Python 3.x, pandas, scikit-learn, re
- **No heavy models.** No transformers. No GPU needed.

## Key Files
| File | Purpose |
|------|---------|
| `sample.csv` | 86 labeled examples (train) |
| `test.csv` | 500K unlabeled (predict) |
| `sample_submission.csv` | Submission template |
| `src/preprocessing/` | Text normalization |
| `src/features/` | TF-IDF + meta features |
| `src/models/` | Task A classifier |
| `src/tasks/` | Tasks B, C, D |
| `src/calibration/` | Confidence scores |
| `src/inference/` | Batch prediction pipeline |

## Rules — NEVER BREAK
- ❌ No pseudo-labeling from test.csv
- ❌ No manual labeling or hardcoded predictions
- ❌ No test text in synthetic data prompts
- ✅ Groq API for direct inference on test = OK
- ✅ Groq API for synthetic training data gen = OK
- ✅ API key must go in `.env` file
- ✅ Declare all external resources in notebook

## Label Priority Order
When multiple classes apply: **1 > 2 > 4 > 3 > 5 > 0**

## Class Definitions
| Label | Class | techniques | action |
|-------|-------|-----------|--------|
| 0 | Legitimate | NONE | 0 |
| 1 | MFS/OTP scam | T1-T6 | 1-5 |
| 2 | Prize/lottery scam | T1-T6 | 1-5 |
| 3 | Fake job/investment | T1-T6 | 1-5 |
| 4 | Delivery/parcel phishing | T1-T6 | 1-5 |
| 5 | Promotional spam | NONE | 0 |

## Submission Format
```csv
id,label,techniques,action,confidence
20001,1,T1|T2,1,0.94
```

## Deadlines
- Kaggle close: 27 Nov 2026, 6:00 PM BST
- ZIP deadline: 27 Nov 2026, 10:00 PM BST

## Conventions
- One function per file. No abstractions.
- All paths relative to project root.
- Random seed: 42 everywhere.
- UTF-8 CSV only.
