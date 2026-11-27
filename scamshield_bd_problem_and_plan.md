# ScamShield BD — NSUCEC NeuraHack 2026 (Preliminary Round)

This file has two parts:

- **Part 1:** the original Kaggle problem statement, kept as given.
- **Part 2:** the 2-hour implementation plan.

---

## Required agent skills (read before doing any work)

Every agent that works on this plan **must** use both skills below and state in its output that it did.

| Skill | Source | Required use |
|---|---|---|
| **ponytail** | github.com/DietrichGebert/ponytail | All code. Keep it minimal: one script, no extra abstractions. Run `/ponytail-review` on the diff before the final submission. |
| **ui-ux-pro-max-skill** | github.com/nextlevelbuilder/ui-ux-pro-max-skill | Any interface work. The core submission has no UI, so this applies only to the optional latency demo for finalists. If no demo is built, say so and skip. |

Claude Code install for ponytail:

```
/plugin marketplace add DietrichGebert/ponytail
/plugin install ponytail@ponytail
```

For ui-ux-pro-max-skill, follow the install steps in its README.

---

# PART 1 — ORIGINAL PROBLEM STATEMENT

## Overview

**NSUCEC NeuraHack 2026 – Preliminary Round**
**ScamShield BD: Advanced Multilingual Conversation Intelligence**

Organizer: North South University Computer & Engineering Club (NSUCEC) · Duration: 24 hours · Teams: 2 to 3 members

## Description

People in Bangladesh regularly receive SMS and chat messages from fraudsters posing as mobile financial service (MFS) agents, delivery providers, telecom operators, recruiters, businesses, or even friends and relatives. These messages arrive in English, Bangla script, Banglish (Bangla written in Latin letters), or a mix of all three, and they are full of spelling variation, informal language, typos, odd spacing, emojis, and deliberate obfuscation.

Your mission is to build ScamShield BD: a system that reads a message or a whole conversation, decides what kind of message it is, recognizes the tactics being used, and predicts what the sender is trying to make the recipient do.

**This is not a keyword-matching task.**

- A legitimate message may mention an OTP, a payment, a parcel, an account, a link, urgency, or a cashback offer.
- A fraudulent conversation may start innocently and reveal its intent only after several exchanges.
- A message may talk about a scam (for example, a friend warning you about one) without being one.

The evaluation therefore includes difficult legitimate examples, multi-message context, unfamiliar scam scenarios, and corrupted text.

All data is synthetic or competition-authored. No real private messages, phone numbers, account numbers, NID numbers, or personally identifying information are used.

## What makes this hard

- **Hard legitimate messages.** Genuine OTP notices, transaction confirmations, delivery updates, bill reminders, and marketing campaigns that look scam-like on the surface.
- **Conversation context.** Records may contain up to 12 messages. The decisive information is not always in the last message.
- **Priority rules.** When several categories apply, a fixed priority order decides the label (see the Data tab).
- **Unseen scenarios.** New brands, new sender identities, new narratives, new combinations of tactics, and different writing styles appear in the hidden evaluation data.
- **Adversarial text.** Character substitutions, Unicode lookalikes, zero-width characters, random spacing and capitalization, emojis, embedded noise strings, and even noise-only records.
- **Very little labeled data.** You receive a small labeled sample and a large unlabeled test set. How you extend the limited supervision is part of the challenge.
- **Scale.** The test set is large, so efficient inference matters.

## Your Tasks

You make one prediction row per test record covering four tasks. Task A is the primary task.

### Task A – Message / conversation classification (`label`)

Predict exactly one of six classes:

| Label | Class | Description |
|---|---|---|
| 0 | Legitimate | Genuine transactional, informational, personal, or service-related message or conversation |
| 1 | MFS/OTP scam | Tries to obtain a PIN, OTP, credentials, or sensitive information, or exploits a claimed mistaken transfer |
| 2 | Prize/lottery scam | Fake winnings, gifts, cashback, or rewards that require a deceptive action to claim |
| 3 | Fake job/investment | Deceptive income, recruitment, task, investment, or crypto-related schemes |
| 4 | Delivery/parcel phishing | Deceptive parcel, customs, delivery-fee, address-confirmation, or tracking-link requests |
| 5 | Promotional spam | Unsolicited or spam-like marketing that is not fraudulent |

### Task B – Attack technique identification (`techniques`)

A multi-label prediction. Output every technique that applies, or `NONE` for records with no technique (non-fraudulent records).

| Code | Technique |
|---|---|
| T1 | Authority or organization impersonation |
| T2 | Credential, OTP, PIN, or sensitive-information harvesting |
| T3 | Advance-fee or payment deception |
| T4 | Prize, reward, lottery, or cashback baiting |
| T5 | Urgency, threat, pressure, trust-building, or other social-engineering manipulation |
| T6 | Task-based earning, fake job, investment, or financial manipulation |

### Task C – Intended victim action (`action`)

Predict the principal action the sender is trying to induce.

| Label | Intended action |
|---|---|
| 0 | No suspicious action requested / informational only |
| 1 | Share, enter, or disclose confidential information or credentials |
| 2 | Transfer money, pay a fee, or make a financial transaction |
| 3 | Click, open, or visit a link or website |
| 4 | Install an application, join a group, or complete a task |
| 5 | Contact, call, reply to, or communicate with the sender or another party |

### Task D – Confidence (`confidence`)

Give a value between 0 and 1: your estimated probability that your Task A label is correct. Be calibrated. Overconfident mistakes are punished.

## Evaluation

Submissions are scored with a composite score (reported on a 0 to 1 scale; higher is better):

```
S = 0.40·F_A + 0.15·F_B + 0.10·F_C + 0.10·F_domain + 0.10·F_robust + 0.05·Calibration + 0.10·F_novel
```

| Component | Weight | Definition |
|---|---|---|
| Task A | 40% | Macro F1 over the six classes |
| Task B | 15% | Macro-averaged F1 over the techniques T1 to T6, computed over all test rows |
| Task C | 10% | Macro F1 over the six action labels |
| Domain shift | 10% | Task A macro F1 on a hidden domain-shift subset |
| Robustness | 10% | Task A macro F1 on a hidden corrupted / noisy-text subset |
| Calibration | 5% | 1 − Brier score of your confidence against whether your Task A label was correct |
| Novel scenarios | 10% | Task A macro F1 on a hidden novel-scenario subset |

### Scoring notes

- Macro F1 gives every class equal weight, so rare classes matter as much as common ones. A class that appears in neither the truth nor your predictions is skipped.
- Hidden subsets are not marked in `test.csv`. Rows can belong to more than one subset.
- If a hidden subset has no rows in the data being scored (for example, on the public leaderboard), that component is dropped and the remaining weights are renormalized. The public leaderboard may therefore show a partial score.
- The public leaderboard is computed on a random portion of the test set and is only a progress indicator. The private leaderboard, computed on the remainder, decides the final ranking. Do not overfit to the public leaderboard.

## Submission file

Your `submission.csv` must contain a header row and one row for every test id, with exactly these columns:

```
id,label,techniques,action,confidence
20001,1,T1|T2,1,0.94
20002,0,NONE,0,0.98
20003,4,T1|T3,2,0.81
```

- Include every test id exactly once and do not alter ids.
- `label` is an integer from 0 to 5.
- `techniques` holds zero or more codes from T1 to T6 separated by `|`. Use the value `NONE` when no technique applies (do not leave the field empty).
- `action` is an integer from 0 to 5.
- `confidence` is a number from 0 to 1.
- No other columns, no blank required fields, no invalid codes.

Invalid files are rejected with an error message.

## Latency and efficiency (separate from the score)

Latency is not part of the composite score. During technical verification, finalists may be asked to demonstrate average and P95 inference time per record, throughput, resource use, and their inference environment. Report API latency separately from local model inference.

## Timeline

All times are Bangladesh Standard Time (BST, UTC+6). Kaggle shows UTC.

| Event | BST | UTC |
|---|---|---|
| Preliminary starts | 26 Nov 2026, 6:00 PM | 26 Nov 2026, 12:00 |
| Preliminary ends | 27 Nov 2026, 6:00 PM | 27 Nov 2026, 12:00 |
| Final ZIP package deadline | 27 Nov 2026, 10:00 PM | 27 Nov 2026, 16:00 |
| Results published; final registration opens | 28 Nov 2026, 2:00 PM | 28 Nov 2026, 08:00 |
| Top 35 final registration deadline (waiting list begins) | 1 Dec 2026, 12:00 PM | 1 Dec 2026, 06:00 |
| Final registration closes | 3 Dec 2026 | 3 Dec 2026 |
| Hackathon Final | 4 Dec 2026 | 4 Dec 2026 |

If Kaggle becomes unavailable, the organizers will announce a backup submission process and any deadline change through the official channel.

## Advancement

1. The Top 60 teams by private leaderboard score are shortlisted for verification.
2. Shortlisted teams' packages are reviewed (reproducibility, compliance, validation without leakage).
3. The Top 35 eligible, verified teams advance to the Hackathon Final.

## Final package

Every team must submit one ZIP file by the deadline above. Full details are in the Rules tab.

Official clarifications are posted in the competition channel and apply equally to all teams. Organizers do not give private clarifications.

Good luck, and build something that protects people from fraud.

---

# PART 2 — IMPLEMENTATION PLAN (2 HOURS)

## Which track?

There is only one track. It is a single Kaggle submission with four prediction columns, and Tasks B, C and D can all be derived from the same model as Task A. The easiest route is to build one strong text classifier and get the other three columns cheaply:

- **Task A (40%)** is the backbone. It also drives the domain, robustness and novelty subsets (30% more).
- **Tasks B (15%) and C (10%)** are multi-label and 6-class heads on the same features. They are largely predictable from the label.
- **Task D (5%)** is calibration of the Task A probabilities, a cheap win.

Approach: CPU-friendly, no large LLMs. They are slow on a big test set and risky on unseen scenarios.

## 0:00–0:15 — Setup and data audit

- [ ] Read the **Data tab** for the exact columns, the **priority order** between categories, and the label rules. It decides ties and is not in the text above.
- [ ] Load train and test. Check class counts, messages per record, the share of noise-only records, and how label, techniques and action relate (crosstab of label vs techniques vs action).
- [ ] Set up 5-fold stratified CV right away. Score everything on out-of-fold macro-F1.

## 0:15–0:35 — Text normalization (biggest gain for the robustness subset)

- [ ] Unicode NFKC, strip zero-width characters, map lookalike characters to Latin or Bangla.
- [ ] Lowercase, collapse repeated spaces and repeated characters, remove emojis and embedded noise strings (keep a noise count as a feature).
- [ ] Join the whole conversation as `[m1] … [m2] …` and also keep the last message separately. Intent often appears mid-conversation.
- [ ] Optional, if time allows: a Banglish-to-Bangla transliteration copy.

## 0:35–1:10 — Task A model

- [ ] Features: char n-grams (`char_wb`, 2–5) and word 1–2-grams in TF-IDF, plus meta features (number of messages, has link, has digits, noise ratio).
- [ ] Classifier: Logistic Regression or LinearSVC with `class_weight="balanced"`. Fast and robust to spelling variation.
- [ ] Second view (optional, drop if the CPU is too slow): a small multilingual sentence embedding (e.g. multilingual-e5-small) plus Logistic Regression, averaged with the TF-IDF probabilities. This helps on unseen scenarios.
- [ ] Hard legitimate cases: inspect OOF errors where genuine OTP notices, transaction confirmations and scam warnings are confused with scams. Add targeted patterns as features, not hard rules.
- [ ] Apply the priority-order rule from the Data tab as post-processing when several classes score close together.

## 1:10–1:30 — Self-training on the unlabeled test set

- [ ] Predict on test, keep only high-confidence rows (e.g. probability ≥ 0.9), add them as pseudo-labels, retrain once.
- [ ] Do at most two rounds, and confirm OOF macro-F1 on the real labels does not drop.

## 1:30–1:45 — Tasks B, C and D

- [ ] **B:** one-vs-rest Logistic Regression for T1–T6 on the same features, with the Task A label probabilities as extra inputs. Tune a per-technique threshold on OOF. Output `NONE` when nothing fires, and force `NONE` for labels 0 and 5 only if the training data shows that is the rule.
- [ ] **C:** a 6-class Logistic Regression on the same features plus the predicted label. Check in the crosstab whether the action is nearly deterministic given the label.
- [ ] **D:** calibrate the Task A probabilities with temperature scaling or isotonic regression fit on OOF predictions. Use the calibrated max probability as `confidence`, clipped to about [0.05, 0.98].

## 1:45–2:00 — Submission and checks

- [ ] Write `submission.csv` with columns `id,label,techniques,action,confidence`.
- [ ] Run a validator: every test id exactly once, label and action in 0–5, techniques joined with `|` using valid codes or `NONE`, confidence in [0,1].
- [ ] Record per-record inference time (finalists may be asked for it).
- [ ] Run `/ponytail-review` on the code, then submit.
- [ ] Keep the code and `requirements.txt` ready for the final ZIP (deadline 10 PM BST, after the 6 PM leaderboard close).

## Notes

- Do not tune to the public leaderboard. The private leaderboard decides the ranking.
- Macro-F1 weights every class equally. Check per-class F1 for the rare classes (prize, delivery, promo), not only accuracy.
- Noise-only records have no content to classify. Check what label the training data gives them, and use low confidence if it is unclear.
