"""Phase 3: Regex pattern engine for Tasks A (label), B (techniques), and C (action)."""

import re

from src.preprocessing.normalize import deleet_text
from src.utils.constants import PRIORITY_ORDER

# Bangla boundary helpers: Python \b treats Bangla combining marks (Mn/Mc) as non-word!
BN_L = r"(?<![\u0980-\u09FF])"
BN_R = r"(?![\u0980-\u09FF])"

# --- Task A class patterns (applied on normalized + de-leeted text) ---

PATTERNS_CLASS_1 = [
    re.compile(r"\b(?:pin|otp|password|passcode|cvv|nid|mpin|tpin)\b"),
    re.compile(rf"{BN_L}(?:পিন|ওটিপি|পাসওয়ার্ড|এনআইডি|গোপন\s*নম্বর){BN_R}"),
    re.compile(r"\b(?:bkash|bikash|nagad|rocket|upay|mcash|surecash|tap|bank|helpline|agent|support|refund)\b.{0,80}\b(?:pin|otp|password|cvv|card|nid|(?:6[\s\-]*digit|login|verification|secret)\s*code)\b"),
    re.compile(r"(?:bhul|vul|ভুল|by\s*mistake|wrong\s*tr[a-z]{4,10}er|accidentally\s*sent|came\s*to\s*your.{0,30}by\s*mistake).{0,85}(?:number|transfer|taka|টাকা|হয়ে গেছে|re[tu]+rn|reutrn|ferot|refund|immediately|agent|send\s*(?:it|money)\s*back|code|otp|pin|trouble)"),
    re.compile(r"(?:ferot|ফেরত|ki[dn]{2}ly\s*re[tu]{2}rn|please\s*re[tu]{2}rn|send\s*it\s*back).{0,60}(?:pin|otp|পিন|taka|টাকা|den|din|দিন|immediately|trouble|bipode|it\b|\+880|01)"),
    re.compile(r"\b(?:account|acc|sim|wallet|অ্যাকাউন্ট)\b.{0,50}(?:\b(?:block|blocked|band|bandh|off|suspend|suspended|verify)\b|বন্ধ|যাচাই)"),
    re.compile(r"(?:share|send|reply|rpely|bolen|pathan|din|dao|read\s*o[ut]+|tell\s*me|দিন|পাঠান|বলুন).{0,45}\b(?:pin|otp|nid|cvv|পিন|(?:the\s*|verification\s*|login\s*|6[\s\-]*digit\s*)?code)\b"),
    re.compile(r"\b(?:pin|otp|cvv|পিন|(?:verification|login|6[\s\-]*digit)\s*code)\b.{0,45}(?:share|send|reply|rpely|bolen|pathan|den|din|dao|দিন|পাঠান|বলুন)"),
    re.compile(r"(?:unusual\s*login|kyc\s*update|expire\s*today|card\s*flag|limit\s*barano|pending\s*refund).{0,80}(?:code|otp|pin|nid|cvv|read)"),
]

PATTERNS_CLASS_2 = [
    re.compile(r"\b(?:jitechen|jitechne|jitar|won|winner|prize|lottery|jackpot|giveaway|mystery\s*box)\b|prizejitechen|woncashback"),
    re.compile(rf"{BN_L}(?:জিতেছ[েো]ন?|পুরস্কার|লটারি|লাকি\s*ড্র)"),
    re.compile(r"\b(?:lucky\s*draw|loyalty\s*reward|spin\s*and\s*win|free\s*(?:smartphone|wi[\-\s]*fi\s*router|iphone|samsung)|toyota\s*car)\b"),
    re.compile(r"\b(?:cashback|ক্যাশব্যাক|reward|rewards\s*app|gift|উপহার|voucher|bonus|বোনাস|stipend)\b.{0,80}\b(?:claim|click|tap|win|selected|select\s*hoy|পেতে|ক্লিক|প্রসেসিং\s*ফি|delive[ry]+\s*ch?a[rg]+e|processing\s*fee|download|install|get\s*tk|fee\s*din|pay)\b"),
    re.compile(r"(?:ঈদ\s*বোনাস|বোনাস!).{0,80}(?:পেতে|প্রসেসিং\s*ফি|ক্লিক|লিঙ্ক|লিংকে)"),
    re.compile(r"(?:congratulations?|অভিনন্দন).{0,60}(?:tk|bdt|taka|টাকা|won|jitechen|জিতেছ|lucky|winner|cashback|জিতার)"),
    re.compile(r"\b(?:\d+\s*(?:lakh|lac|crore)|10,?000|50,?000)\b.{0,30}(?:taka|টাকা|tk).{0,40}(?:jite|won|claim|ক্যাশব্যাক)"),
    re.compile(r"\b(?:free\s*\d+\s*gb\s*data\s*gift|claim\s*(?:your\s*)?free\s*[\d,]+\s*usdt\s*airdrop|answer\s*\d+\s*questions\s*and\s*win|take\s*the\s*\d+[\s\-]*min\s*survey)\b"),
    re.compile(r"(?:motorbike|car|iphone|smartphone|laptop|prize).{0,40}select\s*hoy[ea-z]*"),
]

PATTERNS_CLASS_3 = [
    re.compile(r"(?:work[\s\-]*from[\s\-]*home|part[\s\-]*time\s*job|data\s*entry|abroad\s*job|ghor\s*bose|ghor\s*theke\s*kaj|ঘরে\s*বসে|ঘর\s*থেকে\s*কাজ)"),
    re.compile(r"(?:income|earn|earning|profit|আয়|উপার্জন).{0,50}(?:daily|per\s*day|din\s*e|প্রতিদিন|per\s*month|weekly|guaranteed|tasks?|টাস্ক|home|বসে)"),
    re.compile(r"(?:প্রতিদিন|দৈনিক).{0,30}(?:টাকা|আয়|উপার্জন)"),
    re.compile(r"\b(?:tasks?|টাস্ক|youtube|facc?ebook\s*page|like)\b.{0,70}\b(?:earn|income|commission|taka|টাকা|tk|refund|unlock|join|গ্রুপ|group)\b"),
    re.compile(r"(?:repay|refund)\s*(?:with|\+)\s*\d+%\s*commission|buy\s*gift\s*cards?"),
    re.compile(r"(?:lok\s*niche|লোক\s*নিচ্ছে|is\s*hiring|brand\s*ambassador|selected\s*(?:at|as)|[a-z\-]+\s+e\s+select\s*hoyechen).{0,80}(?:beton|salary|বেতন|deposit|task|ghor\s*theke|রেজিস্ট্রেশন\s*ফি|earn|pay\s*tk|tk\s*\d+\s*fee|kit)"),
    re.compile(r"\b(?:invest|investment|বিনিয়োগ|crypto|bitcoin|btc|trading\s*signals?|double\s*your\s*money|দ্বিগুণ)\b"),
    re.compile(r"(?:join|যোগ\s*দিন).{0,40}(?:whatsapp|telegram|vip|group|হোয়াটসঅ্যাপ)|(?:whatsapp|telegram).{0,25}(?:join|যোগ)"),
    re.compile(r"\b(?:deposit|registration\s*fee|visa\s*fee|security\s*first|enroll\s*now)\b.{0,50}(?:tk|taka|job|position|confirm|course|guaranteed|task\s*unlock)"),
    re.compile(r"(?:earn\s*\$\d+|tk\s*\d+[,0-9]*\s*per\s*(?:task|month|day))"),
]

PATTERNS_CLASS_4 = [
    re.compile(r"\b(?:parcel|package|courier|delivery|customs)\b.{0,70}\b(?:fee|charge|duty|pay|atke|held|hold|address\s*confirm|confirm\s*address|attempt\s*failed|couldn'?t\s*be\s*deliver|redelivery|returned|call\s*(?:korun|01)|link)\b"),
    re.compile(rf"(?:পার্সেল|কুরিয়ার|ডেলিভারি|কাস্টমস).{{0,70}}(?:ফি|চার্জ|পরিশোধ|আটকে|ব্যর্থ|ঠিকানা\s*আপডেট|হোল্ড|লিংক|লিঙ্ক)"),
    re.compile(r"(?:delivery\s*(?:fee|charge)|customs\s*(?:hold|duty)|shipping\s*charge|storage\s*fee|ডেলিভারি\s*চার্জ|ডেলিভারি\s*ব্যর্থ|ঠিকানা\s*আপডেট)"),
    re.compile(r"(?:parcel|পার্সেল).{0,30}(?:atke|আটকে|held|returned)"),
    re.compile(r"(?:address\s*(?:confirmation|vul|ভুল)|confirm\s*address|update\s*address).{0,60}(?:parcel|package|delivery|hxxp|https?|call)"),
]

PATTERNS_CLASS_5 = [
    re.compile(r"\b(?:offer|discount|flash\s*sale|weekend\s*sale|end\s*of\s*season|mega\s*offer|combo|voucher|promo|promotion)\b"),
    re.compile(rf"{BN_L}(?:অফার|ডিসকাউন্ট|ছাড়|সেল|রিচার্জে\s*পান|শর্ত\s*প্রযোজ্য){BN_R}"),
    re.compile(r"\d+%\s*(?:off|discount|cashbac[k]?|emi|porjonto\s*chhar|ছাড়)"),
    re.compile(r"\b(?:buy\s*\d+\s*get\s*\d+|1\s*ta\s*kinle\s*1\s*ta\s*free|shortto\s*projojjo|limited\s*time\s*only|code:\s*[a-z0-9]+|use\s*code\s+[a-z0-9]+|t&c\s*apply|order\s*now|today\s*only|admission\s*(?:going\s*on|cholche))\b"),
    re.compile(r"\b(?:install\s*our\s*app|dream\s*(?:apartment|flat)|easy\s*installment|vouchers?\s*up\s*to|refer\s*a\s*friend.{0,30}(?:earn|credit))\b"),
    re.compile(r"(?:taka\s*recharge\s*e\s*\d+[gm]b\s*extra\s*pan|ঈদ\s*উপলক্ষে|সব\s*পণ্যে|আজই\s*কিনুন|ডায়াল\s*করুন\s*\*\d)"),
]

# Explicit credential/payment demand guard: prevents scam messages appending "kauke bolben na" from triggering legit override
SCAM_DEMAND_GUARD = re.compile(
    r"(?:\b(?:pin|otp|cvv|card\s*number|code\s*ta)\b.{0,40}\b(?:den|din|dao|pathan|bolen|reply|send|share\s*korun)\b)|"
    r"(?:\b(?:den|din|dao|pathan|bolen|send)\b.{0,40}\b(?:pin|otp|cvv|card\s*number|nid)\b)"
)
SCAM_WARNING_EXEMPT = re.compile(r"(?:eta\s*scam|keu\s*pin\s*chaile\s*dibi\s*na|interview\s*schedule)")

# Legitimate anti-patterns (strong signals that override surface keywords when not demanding credentials)
PATTERNS_LEGIT_OVERRIDE = [
    re.compile(r"(?:never\s*share|do\s*not\s*share|don'?t\s*share|we\s*never\s*ask|never\s*call\s*you\s*to\s*ask).{0,50}(?:otp|pin|code|it\b)"),
    re.compile(r"(?:otp|pin|password).{0,50}(?:never\s*share|do\s*not\s*share|don'?t\s*share|kauke\s*bolben\s*na|kauke\s*diben\s*na|kauke\s*dibenna|kauke\s*share\s*korben\s*na?|কাউকে\s*বলবেন\s*না|bank\s*er\s*lokeo\s*na)"),
    re.compile(r"(?:keu\s*pin\s*chaile\s*dibi\s*na|eta\s*scam|share\s*your\s*trip\s*pin\s*only\s*with\s*the\s*rider)"),
    re.compile(r"(?:otp|verification\s*code)\s*(?:is|:)?\s*\d{4,8}.*(?:kauke\s*bolben\s*na|valid|meyad)"),
    re.compile(r"(?:cash[\s\-]*out|ক্যাশ\s*আউট|rec[ah]{2,3}rge|payment|debited|credited|received|add\s*money|pathano\s*hoyeche|পরি?শোধ).{0,70}(?:successful|সফল|trxid|txid|avl\s*bal|has\s*been\s*credited|to\s*a/c)"),
    re.compile(r"(?:টাকা\s*পেয়েছেন.{0,30}ট্রানজেকশন\s*আইডি|apni\s*tk\s*[\d,]+\s*peyechen.{0,45}theke.{0,30}balance|add\s*hoyeche.{0,30}current\s*balance)"),
    re.compile(r"(?:want\s*cash\s*out\s*\d+.{0,40}send\s*money\s*to\s*agent|thanks\s*for\s*the\s*tk.{0,30}return\s*it\s*on)"),
    re.compile(r"(?:out\s*for\s*delivery\s*today|shipped\s*and\s*will\s*arrive|ship\s*hoyeche|was\s*delivered|arrived\s*at\s*\S+\s*hub.*collect\s*from\s*branch|rider\s*called.*deliver)"),
    re.compile(r"(?:cod\s*(?:tk|taka|bdt)?\s*[\d,]+.*ready\s*rakhun|(?:parcel|পার্সেল)\s*[a-z0-9]+\s*(?:ajke|আজ)?\s*(?:deliver|ডেলিভারি)\s*(?:hobe|হবে))"),
    re.compile(r"(?:interview\s*(?:schedule|wednesday|thursday|sunday|monday|tuesday)|appointment\s*is\s*tomorrow|meeting\s*moved\s*to|book\s*you\s*reserved|exam\s*er\s*routine|application\s*at\s*\S+\s*has\s*been\s*received|registration\s*for\s*(?:spring|fall|summer)\s*starts|pay\s*tuition\s*via\s*bank\s*booth)"),
    re.compile(r"(?:electricity\s*bill|nesco|desco|wasa|titas|dpdc|breb|palli\s*bidyut|bill\s*(?:for|of)\s*(?:tk|oct|nov|dec|jan|[a-z]+)|mas\s*er\s*bill|pack\s*expires\s*on).{0,80}(?:due|last\s*date|shesh\s*tarikh|শেষ\s*তারিখ|mygp|breb|pay\s*via\s*app|dial\s*\*[\d*]+#)"),
]

CLASS_PATTERNS = {
    1: PATTERNS_CLASS_1,
    2: PATTERNS_CLASS_2,
    3: PATTERNS_CLASS_3,
    4: PATTERNS_CLASS_4,
    5: PATTERNS_CLASS_5,
}

# --- Task B technique patterns ---
TECH_T1_RE = re.compile(
    r"\b(?:nagad|rocket|upay|mcash|surecash|tap|gp|grameenphone|robi|banglalink|teletalk|skitto|"
    r"daraz|pathao|sundarban|sa\s*paribahan|dhl|fedex|redx|steadfast|unilever|beximco|bank|helpline|agent|"
    r"support|courier|customs|refund\s*team|hr|bdjobs)\b|"
    r"\bbkash\b.{0,40}\b(?:agent|helpline|anniversary|account|verify|bonus|officer|team|limited)\b|"
    r"(?:নগদ|বিকাশ|রকেট|এজেন্ট|কাস্টমস|কুরিয়ার|প্রিয়\s*গ্রাহক)"
)
TECH_T2_RE = re.compile(
    r"\b(?:pin|otp|password|passcode|nid|cvv|card\s*number|expiry|6[\s\-]*digit\s*code)\b|"
    rf"{BN_L}(?:পিন|ওটিপি|পাসওয়ার্ড|এনআইডি){BN_R}"
)
TECH_T3_RE = re.compile(
    r"\b(?:fee|charge|duty|deposit|pay|payment|invest|enroll|registration)\b|"
    r"(?:bhul|vul|by\s*mistake|wrong\s*transfer).{0,35}(?:taka|number|return)|"
    r"(?:পরিশোধ|বিনিয়োগ|চার্জ|ফি)"
)
TECH_T4_RE = re.compile(
    r"\b(?:won|winner|jitechen|jitechne|jitar|prize|lottery|lucky\s*draw|reward|gift|cashback|bonus|spin)\b|"
    r"(?:জিতেছ|পুরস্কার|লটারি|লাকি\s*ড্র|ক্যাশব্যাক|উপহার|বোনাস)"
)
TECH_T5_RE = re.compile(
    r"\b(?:within\s*\d+[a-z]*|expires?|block|band|off\s*hoye|bipode|urgent|ekhoni|unusual\s*login|"
    r"returned|congratulations?|amar\s*job\s*jabe|guaranteed|vip|failed|claim\s*(?:within|now)|immediately)\b|"
    r"(?:এখনই|আজই|বন্ধ\s*হয়ে\s*যাবে|অভিনন্দন|বিপদে|ক্লিক\s*করুন|ব্যর্থ)"
)
TECH_T6_RE = re.compile(
    r"\b(?:tasks?|income|earn|earning|work[\s\-]*from[\s\-]*home|part[\s\-]*time|abroad\s*job|"
    r"data\s*entry|freelancing|invest|crypto|bitcoin|btc|double|commission|like\s*e\s*\d+|ghor\s*theke\s*kaj|lok\s*niche)\b|"
    r"(?:ঘরে\s*বসে|ঘর\s*থেকে\s*কাজ|আয়|উপার্জন|টাস্ক|বিনিয়োগ|লোক\s*নিচ্ছে)"
)

# --- Task C action patterns ---
ACT_1_RE = re.compile(
    r"\b(?:pin|otp|password|nid|cvv|card\s*number|6[\s\-]*digit\s*code|name\s*and\s*address)\b|"
    rf"{BN_L}(?:পিন|ওটিপি|এনআইডি){BN_R}"
)
ACT_2_RE = re.compile(
    r"\b(?:pay|deposit|ferot|invest|enroll|return\s*it|reutrn\s*it|send\s*(?:tk|taka|money)|(?:delivery|processing|storage|registration)\s*(?:fee|charge)|fee\s*din|customs.{0,20}(?:duty|pay))\b|(?:পরিশোধ|ফেরত|ফি\s*\d*\s*টাকা\s*দিন)"
)
ACT_4_RE = re.compile(
    r"\b(?:install|download|apk|join|complete\s*\d+\s*tasks|subscribe|task\s*unlock)\b|(?:যোগ\s*দিন|গ্রুপে|group\s*e)"
)
ACT_3_RE = re.compile(
    r"(?:https?://|hxxps?://|\[\.\]|\b(?:click|tap|link)\b|লিংকে|লিঙ্কে|যান)"
)
ACT_5_RE = re.compile(
    r"\b(?:call|whatsapp|reply|contact)\b|01[x\d]{8,9}|যোগাযোগ\s*করুন"
)


def score_task_a(clean_text: str, noise_ratio: float = 0.0) -> tuple[int, dict[int, int], float]:
    """Return (predicted_label, class_scores, confidence_proxy) using regex + priority rules."""
    if not clean_text or noise_ratio >= 0.75:
        return 0, {c: 0 for c in range(6)}, 0.85

    norm_text = deleet_text(clean_text)

    legit_hits = sum(1 for p in PATTERNS_LEGIT_OVERRIDE if p.search(norm_text))
    has_cred_demand = bool(SCAM_DEMAND_GUARD.search(norm_text)) and not bool(SCAM_WARNING_EXEMPT.search(norm_text))

    scores: dict[int, int] = {0: legit_hits}
    for label, patterns in CLASS_PATTERNS.items():
        scores[label] = sum(1 for p in patterns if p.search(norm_text))

    max_scam = max(scores[c] for c in (1, 2, 3, 4, 5))

    # Strong legitimate notice overrides surface keyword overlap unless explicit credential demand is present
    if legit_hits > 0 and not has_cred_demand:
        return 0, scores, min(0.95, 0.78 + 0.08 * legit_hits)

    if max_scam == 0:
        return 0, scores, 0.50 if legit_hits == 0 else 0.85

    # Priority order: stop at the first matching category (1 > 2 > 4 > 3 > 5 > 0)
    for label in PRIORITY_ORDER:
        if label == 0:
            continue
        sc = scores[label]
        if sc > 0:
            conf = min(0.95, 0.55 + 0.12 * sc)
            return label, scores, round(conf, 4)

    return 0, scores, 0.50


def predict_techniques(clean_text: str, pred_label: int) -> str:
    """Predict Task B pipe-separated techniques or NONE."""
    if pred_label in (0, 5):
        return "NONE"

    norm_text = deleet_text(clean_text)
    techs = []
    if TECH_T1_RE.search(norm_text):
        techs.append("T1")
    if TECH_T2_RE.search(norm_text):
        techs.append("T2")
    if TECH_T3_RE.search(norm_text):
        techs.append("T3")
    if TECH_T4_RE.search(norm_text) or pred_label == 2:
        techs.append("T4")
    if TECH_T5_RE.search(norm_text):
        techs.append("T5")
    if TECH_T6_RE.search(norm_text) or pred_label == 3:
        techs.append("T6")

    ordered = [t for t in ("T1", "T2", "T3", "T4", "T5", "T6") if t in techs]
    if not ordered:
        fallback = {1: "T2", 2: "T4", 3: "T6", 4: "T1|T3"}
        return fallback.get(pred_label, "NONE")
    return "|".join(ordered)


def predict_action(clean_text: str, pred_label: int) -> int:
    """Predict Task C intended victim action (0..5)."""
    if pred_label in (0, 5):
        return 0
    norm_text = deleet_text(clean_text)
    if ACT_1_RE.search(norm_text):
        return 1
    if ACT_2_RE.search(norm_text):
        return 2
    if ACT_4_RE.search(norm_text):
        return 4
    if ACT_3_RE.search(norm_text):
        return 3
    if ACT_5_RE.search(norm_text):
        return 5

    defaults = {1: 1, 2: 3, 3: 4, 4: 2}
    return defaults.get(pred_label, 0)


def predict_record(clean_text: str, noise_ratio: float = 0.0) -> dict:
    """Run full regex classification for Tasks A, B, C, and confidence proxy."""
    label, scores, conf = score_task_a(clean_text, noise_ratio=noise_ratio)
    techniques = predict_techniques(clean_text, label)
    action = predict_action(clean_text, label)
    return {
        "label": label,
        "techniques": techniques,
        "action": action,
        "confidence": conf,
        "scores": scores,
    }
