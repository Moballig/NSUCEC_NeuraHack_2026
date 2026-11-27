"""Phase 4.2: Generate synthetic Bangladesh SMS/chat examples via Groq API.

Compliance: Never passes test.csv records or text in prompts (ruls.txt Section 3).
"""

import csv
import json
import time
from pathlib import Path

from src.utils.constants import ROOT_DIR
from src.utils.groq_client import chat_completion

SYNTHETIC_CSV = ROOT_DIR / "data" / "synthetic" / "synthetic_train.csv"

CLASS_SPECS = {
    0: {
        "name": "Legitimate",
        "guidance": (
            "Genuine SMS/chats: bank debit/credit notices, genuine OTP delivery warning "
            "('never share' / 'kauke bolben na'), genuine parcel shipped/arrived notices, "
            "utility bill reminders, normal friend/family chats about money or PINs, "
            "scam warnings where someone warns a friend about a scam. "
            "MUST set techniques='NONE' and action=0."
        ),
    },
    1: {
        "name": "MFS/OTP scam",
        "guidance": (
            "bKash/Nagad/Rocket/Upay/bank impersonation or mistaken transfer ('bhul kore taka gese') "
            "asking for PIN, OTP, password, NID, card CVV, or money return. "
            "Use techniques from T1,T2,T3,T5 joined by '|' and action mostly 1 (credentials) or 2 (pay/return money)."
        ),
    },
    2: {
        "name": "Prize/lottery scam",
        "guidance": (
            "Fake lucky draw, cashback, Eid/anniversary gift, free smartphone/car/data, "
            "requiring user to click phishing link (action=3), pay processing/delivery fee (action=2), "
            "download APK (action=4), reply with details (action=1), or WhatsApp/call (action=5). "
            "Include T4 plus applicable T1,T3,T5."
        ),
    },
    3: {
        "name": "Fake job/investment",
        "guidance": (
            "Part-time work-from-home, YouTube/Facebook like tasks, unrealistic daily income, "
            "abroad visa job fee, crypto/Bitcoin doubling, data entry registration fee. "
            "Always include T6 plus applicable T1,T3,T5; action mostly 4 (join Telegram/WhatsApp/task), "
            "2 (pay registration/invest), or 5 (call)."
        ),
    },
    4: {
        "name": "Delivery/parcel phishing",
        "guidance": (
            "Unexpected parcel held at customs/courier (SA Paribahan, Sundarban, Pathao, DHL, RedX, Steadfast) "
            "asking for storage/customs/delivery fee (action=2), clicking tracking/address link (action=3), "
            "or calling fake courier number (action=5). Use techniques from T1,T3,T5."
        ),
    },
    5: {
        "name": "Promotional spam",
        "guidance": (
            "Ordinary non-fraudulent marketing: telecom data bundles, Eid discounts, restaurant combos, "
            "app promo codes, real estate/coaching ads, flash sales. No credential theft or fake prize traps. "
            "MUST set techniques='NONE' and action=0."
        ),
    },
}

SYSTEM_PROMPT = (
    "You generate synthetic labeled training data for ScamShield BD (Bangladesh SMS & chat scam detection). "
    "Return valid JSON only: {\"items\": [{\"text\": ..., \"label\": int, \"techniques\": str, \"action\": int}]}. "
    "Phone numbers must be masked like 01XXXXXXXXX and phishing URLs defanged like hxxps://example[.]top. "
    "Do not repeat templates."
)


def _build_prompt(label: int, batch_idx: int, count: int) -> str:
    spec = CLASS_SPECS[label]
    style_mix = (
        "Include ~35% Banglish, ~25% Bangla script (বাংলা), ~25% English, ~15% mixed Bangla+English. "
        "Make ~30% multi-message conversations using ' ||| ' delimiter (3 to 8 turns with S:/R: or A:/B: or [Sender]/[You]:), "
        "where intent may appear mid-conversation. Include occasional typos, odd spacing, and 1-2 adversarial obfuscations."
    )
    return (
        f"Generate {count} diverse, realistic synthetic messages for Class {label} ({spec['name']}), batch {batch_idx}.\n"
        f"Class rules: {spec['guidance']}\n"
        f"Style & language rules: {style_mix}\n"
        f"Valid technique codes: T1 (impersonation), T2 (credential harvesting), T3 (payment/advance-fee), "
        f"T4 (prize/cashback bait), T5 (urgency/social engineering), T6 (fake job/task/investment), or NONE.\n"
        f"Valid action codes: 0 (none/info), 1 (share credentials), 2 (pay/transfer), 3 (click link), "
        f"4 (install app/join group/task), 5 (call/reply/contact).\n"
        f"Output strictly JSON object with key 'items' containing {count} objects."
    )


def _parse_items(raw_json: str, expected_label: int) -> list[dict]:
    data = json.loads(raw_json)
    items = data.get("items", []) if isinstance(data, dict) else []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        tech = str(item.get("techniques", "NONE")).strip().upper() or "NONE"
        try:
            act = int(item.get("action", 0))
        except (TypeError, ValueError):
            act = 0
        if expected_label in (0, 5):
            tech = "NONE"
            act = 0
        out.append({
            "text": text,
            "label": expected_label,
            "techniques": tech,
            "action": act,
        })
    return out


def _save_rows(rows: list[dict]) -> None:
    SYNTHETIC_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SYNTHETIC_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "text", "label", "techniques", "action"])
        writer.writeheader()
        writer.writerows(rows)


def generate_synthetic_dataset(batches_per_class: int = 2, per_batch: int = 25) -> list[dict]:
    """Generate synthetic examples across all 6 classes via Groq API (incremental save)."""
    all_rows: list[dict] = []
    if SYNTHETIC_CSV.exists():
        with open(SYNTHETIC_CSV, "r", encoding="utf-8", newline="") as f:
            all_rows = list(csv.DictReader(f))

    existing_counts = {c: sum(1 for r in all_rows if int(r["label"]) == c) for c in CLASS_SPECS}
    next_id = max([int(r["id"]) for r in all_rows], default=90000) + 1
    target_per_class = batches_per_class * per_batch

    for label in sorted(CLASS_SPECS):
        have = existing_counts.get(label, 0)
        if have >= target_per_class:
            print(f"Class {label}: already have {have} rows, skipping")
            continue
        needed_batches = max(1, (target_per_class - have + per_batch - 1) // per_batch)
        for b in range(1, needed_batches + 1):
            prompt = _build_prompt(label, b, per_batch)
            raw = chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=8192,
                json_mode=True,
            )
            parsed = _parse_items(raw, label)
            for r in parsed:
                r["id"] = str(next_id)
                next_id += 1
                all_rows.append(r)
            _save_rows(all_rows)
            print(f"Class {label} batch {b}/{needed_batches}: +{len(parsed)} rows (total {len(all_rows)})", flush=True)
            time.sleep(12.0)

    print(f"Saved {len(all_rows)} synthetic rows to {SYNTHETIC_CSV}")
    return all_rows


if __name__ == "__main__":
    generate_synthetic_dataset(batches_per_class=2, per_batch=25)
