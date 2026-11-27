# Implementation Plan — ScamShield BD

## Approach: Regex + Groq + Light ML

```
Input (500K messages)
    ↓
[1] Normalize text (Unicode, zero-width, lowercase, collapse)
    ↓
[2] Regex pattern engine → per-class score (0-5)
    ↓
[3] Priority tie-break: 1 > 2 > 4 > 3 > 5 > 0
    ↓
[4] Low-confidence records → Groq API (llama-3.x-70b)
    ↓
[5] Derive techniques (T1-T6) + action (0-5) from label + patterns
    ↓
[6] Calibrate confidence via isotonic regression on OOF
    ↓
[7] Write submission.csv
```

---

## Phase 1 — Data Audit (10 min)

**Goal:** Understand what 86 samples look like. Map label↔techniques↔action relationships.

```python
# src/preprocessing/audit.py
# Load sample.csv
# Print: shape, dtypes, nulls, label value_counts
# Crosstab: label × techniques, label × action
# Count: conversations (|||), Bangla chars, links, digits
# Output: data/processed/data_audit.json
```

**Key findings to capture:**
- Which techniques map to which labels
- Whether action is deterministic given label
- Bangla vs English vs Banglish ratio
- Average message count in conversations

---

## Phase 2 — Text Normalization (15 min)

**Goal:** Clean text so regex patterns work reliably on adversarial input.

```python
# src/preprocessing/normalize.py
import re, unicodedata

def normalize(text):
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)  # zero-width
    text = text.lower()
    text = re.sub(r'(.)\1{2,}', r'\1\1', text)  # collapse repeats
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

```python
# src/preprocessing/conversation.py
def parse_conversation(text):
    messages = text.split('|||')
    messages = [m.strip() for m in messages]
    full = ' [SEP] '.join(messages)
    last = messages[-1] if messages else text
    return full, last, len(messages)
```

**Apply to both sample.csv and test.csv (batch for 500K).**

---

## Phase 3 — Regex Pattern Engine (30 min) ← CORE WORK

**Goal:** Build regex pattern sets for each class. Score each message. This is the backbone.

### Class 1 — MFS/OTP Scam
```python
patterns_class1 = [
    r'\b(pin|otp|password|nid|গোপন|পিন)\b',
    r'\b(bkash|bikash|nagad|rocket|upay)\b.*\b(pin|otp|password)\b',
    r'bhul\s*(number|transfer|taka|টাকা)',
    r'(ferot|ফেরত).*(pin|পিন|otp)',
    r'(agent|এজেন্ট).*(pin|পিন)',
    r'(verify|confirm).*(account|otp|pin)',
    r'(mistaken?\s*transfer|ভুল\s*ট্রান্সফার)',
    r'(credential|secret|goponiyo)',
]
```

### Class 2 — Prize/Lottery
```python
patterns_class2 = [
    r'\b(jitechen|জিতেছেন|winner|won|prize|lottery|পুরস্কার)\b',
    r'\b(cashback|reward|gift|উপহার)\b.*\b(claim|click|collect)\b',
    r'(congratulation|অভিনন্দন)',
    r'\b(lakh|lac|crore|কোটি)\s*(taka|টাকা|tk)\b',
]
```

### Class 3 — Fake Job/Investment
```python
patterns_class3 = [
    r'\b(income|earn|আয়|উপার্জন)\b.*\b(daily|দৈনিক|ghor|ঘরে|home)\b',
    r'\b(invest|বিনিয়োগ|crypto|bitcoin|trading)\b',
    r'\b(task|টাস্ক)\b.*\b(earn|income|taka|টাকা)\b',
    r'\b(work.from.home|ঘরে\s*বসে)\b',
    r'\b(join|যোগ)\b.*(whatsapp|telegram|group)',
    r'\b(double|দ্বিগুণ)\b.*\b(money|taka|টাকা)\b',
    r'(recruitment|hiring)\s*fee',
]
```

### Class 4 — Delivery/Parcel Phishing
```python
patterns_class4 = [
    r'\b(parcel|পার্সেল|delivery|ডেলিভারি)\b.*\b(fee|charge|pay|দিন)\b',
    r'\b(customs|কাস্টমস)\b.*\b(pay|fee|charge)\b',
    r'\b(atke|আটকে)\b.*\b(parcel|পার্সেল)\b',
    r'\b(tracking|ট্র্যাকিং)\b.*\b(link|click)\b',
    r'(delivery\s*fee|shipping\s*charge)',
]
```

### Class 5 — Promotional Spam
```python
patterns_class5 = [
    r'\b(offer|অফার|discount|ডিসকাউন্ট|sale|সেল)\b',
    r'\b(limited\s*time|সীমিত\s*সময়)\b',
    r'\b(buy\s*one|bogo|flash\s*sale)\b',
    r'\b(promo|promotion|deal)\b',
    r'\b(subscribe|signup|download\s*app)\b',
    r'(\d+%\s*(off|discount|ছাড়))',
]
```

### Class 0 — Legitimate (anti-patterns: match these = NOT scam)
```python
patterns_legit = [
    r'(your\s*otp\s*is\s*\d+.*do\s*not\s*share)',  # OTP delivery
    r'(transaction|লেনদেন).*(successful|সফল)',       # transaction confirm
    r'(balance|ব্যালেন্স)\s*\d+',                    # balance info
    r'(order|অর্ডার)\s*#?\w+.*(shipped|delivered|out\s*for)',
    r'(warning|সতর্ক).*(scam|fraud|প্রতারণা)',       # scam warning = legit
]
```

### Scoring Logic
```python
def classify(text):
    scores = {}
    for label, patterns in all_patterns.items():
        scores[label] = sum(1 for p in patterns if re.search(p, text, re.IGNORECASE))

    # Anti-pattern: legit patterns override scam
    if scores.get(0, 0) > 0 and max(scores.values()) == scores[0]:
        return 0, scores[0]

    # Priority order for ties: 1 > 2 > 4 > 3 > 5 > 0
    priority = [1, 2, 4, 3, 5, 0]
    best_label = 0
    best_score = 0
    for label in priority:
        if scores.get(label, 0) > best_score:
            best_label = label
            best_score = scores[label]
        elif scores.get(label, 0) == best_score and best_score > 0:
            best_label = label  # priority order wins ties
            break
    return best_label, best_score
```

---

## Phase 4 — Synthetic Data via Groq (15 min)

**Goal:** Generate 300-600 labeled examples to train ML fallback.

```python
# src/features/synthetic_gen.py
# For each class: prompt Groq llama-3.x-70b to generate 50 examples
# Include: Bangla, English, Banglish, conversations
# Include: adversarial noise variants
# Save: data/synthetic/synthetic_train.csv
# Merge: sample.csv + synthetic → data/augmented/train_augmented.csv
```

**Prompt template:**
```
Generate {n} realistic SMS/chat messages for class "{class_name}" in Bangladesh context.
Mix English, Bangla, and Banglish. Include conversations with ||| delimiter.
Include natural typos, abbreviations, and informal phrasing.
Output CSV format: text,label,techniques,action
```

---

## Phase 5 — TF-IDF + LR Fallback (15 min)

**Goal:** ML model for records where regex scores 0 on everything.

```python
# src/models/task_a.py
# TF-IDF: char_wb (2,5) + word (1,2), max_features=50000
# Meta features: num_messages, has_link, has_digits, text_length, bangla_ratio
# LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000)
# 5-fold CV on augmented train
# Save: OOF predictions, model, vectorizer
```

---

## Phase 6 — Ensemble (10 min)

**Goal:** Combine regex + ML + optional Groq for final prediction.

```
confidence_regex = regex_score / max_possible_score
confidence_ml = max(ml_probabilities)

if confidence_regex >= 0.5:
    use regex label
elif confidence_ml >= 0.7:
    use ml label
else:
    call Groq API for this record (batch low-conf records)
```

For 500K records, expect ~90% handled by regex, ~8% by ML, ~2% by Groq API.

---

## Phase 7 — Tasks B, C, D (10 min)

### Task B — Techniques
```python
# Rule-based from label:
# label 0,5 → NONE
# label 1 → check T1 (impersonation regex), T2 (credential regex), T5 (urgency)
# label 2 → T3 (advance fee), T4 (prize bait), T5
# label 3 → T6 (fake job), T3, T5
# label 4 → T1, T3, T5
```

### Task C — Action
```python
# Rule-based from label + text:
# label 0,5 → action 0
# label 1 → action 1 (share credentials)
# label 2 → action 2 (pay) or 3 (click link)
# label 3 → action 4 (join group/task) or 2 (pay)
# label 4 → action 2 (pay) or 3 (click link)
# Refine with regex: has_link → 3, has_payment_request → 2
```

### Task D — Confidence
```python
# Calibrate using ensemble confidence score
# Clip to [0.05, 0.98]
# High regex match count → high confidence
# No matches anywhere → low confidence (0.3-0.5)
```

---

## Phase 8 — Inference (15 min)

```python
# src/inference/predict.py
# 1. Load test_clean.csv (500K rows)
# 2. For each row: regex classify → label, score
# 3. Low-score rows: ML predict
# 4. Still low: batch to Groq API
# 5. Derive techniques, action from label + text
# 6. Calibrate confidence
# 7. Write submission.csv
# 8. Validate format
```

---

## Phase 9 — Packaging (10 min)

```
final_package/
├── submission.csv          # matches Kaggle selected submission
├── scamshield_bd.ipynb     # full reproducible pipeline
├── .env                    # GROQ_API_KEY=gsk_xxx
└── README.md               # run instructions
```

ZIP name: `NeuraHack2026_<TeamName>_<TeamCode>.zip`

---

## Time Budget

| Phase | Minutes | Agents |
|-------|---------|--------|
| 1. Data audit | 10 | A, F |
| 2. Normalization | 15 | A |
| 3. Regex engine | 30 | B |
| 4. Synthetic data (Groq) | 15 | B |
| 5. TF-IDF + LR | 15 | C |
| 6. Ensemble | 10 | C |
| 7. Tasks B/C/D | 10 | D, E |
| 8. Inference | 15 | G |
| 9. Packaging | 10 | H |
| **Total** | **~130 min** | |

Phases 1+3+4 can run parallel. Phases 7 D+E run parallel. Buffer: ~50 min.
