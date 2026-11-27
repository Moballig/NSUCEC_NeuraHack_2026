"""Phase 2.1: Unicode, zero-width, lookalike, repeat, emoji, and noise normalization."""

import re
import unicodedata

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufe00-\ufe0f]")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u27BF"
    "\u2300-\u23FF"
    "]",
    flags=re.UNICODE,
)
URL_RE = re.compile(r"(?:https?|hxxps?)://\S+|www\.\S+", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d")
REPEAT_RE = re.compile(r"([a-z])\1{2,}")
SPACE_RE = re.compile(r"\s+")

# Common Cyrillic and Greek homoglyphs observed in adversarial Latin/Banglish text
LOOKALIKE_MAP = str.maketrans({
    "\u0410": "A", "\u0430": "a",  # Cyrillic А, а
    "\u0412": "B", "\u0432": "b",  # В, в
    "\u0421": "C", "\u0441": "c",  # С, с
    "\u0415": "E", "\u0435": "e",  # Е, е
    "\u0401": "E", "\u0451": "e",  # Ё, ё
    "\u041d": "H", "\u043d": "h",  # Н, н
    "\u0406": "I", "\u0456": "i",  # І, і
    "\u0408": "J", "\u0458": "j",  # Ј, ј
    "\u041a": "K", "\u043a": "k",  # К, к
    "\u041c": "M", "\u043c": "m",  # М, м
    "\u041e": "O", "\u043e": "o",  # О, о
    "\u0420": "P", "\u0440": "p",  # Р, р
    "\u0405": "S", "\u0455": "s",  # Ѕ, ѕ
    "\u0422": "T", "\u0442": "t",  # Т, т
    "\u0423": "Y", "\u0443": "y",  # У, у
    "\u0425": "X", "\u0445": "x",  # Х, х
    "\u0391": "A", "\u03b1": "a",  # Greek Α, α
    "\u0392": "B", "\u03b2": "b",  # Β, β
    "\u0395": "E", "\u03b5": "e",  # Ε, ε
    "\u0399": "I", "\u03b9": "i",  # Ι, ι
    "\u039a": "K", "\u03ba": "k",  # Κ, κ
    "\u039c": "M", "\u03bc": "m",  # Μ, μ
    "\u039d": "N", "\u03bd": "n",  # Ν, ν
    "\u039f": "O", "\u03bf": "o",  # Ο, ο
    "\u03a1": "P", "\u03c1": "p",  # Ρ, ρ
    "\u03a4": "T", "\u03c4": "t",  # Τ, τ
    "\u03a7": "X", "\u03c7": "x",  # Χ, χ
})

CONSONANT_CLUSTER_RE = re.compile(r"[bcdfghjklmnpqrstvwxyz]{5,}")
ASCII_ALPHA_RE = re.compile(r"^[a-z0-9]+$")
LEET_TABLE = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})
LEET_TOKEN_RE = re.compile(r"\b(?=[a-z0-9:]*[a-z])[a-z0-9:]+\b")


def deleet_text(clean_text: str) -> str:
    """Normalize leetspeak & split-colon obfuscations inside alphabetic tokens (e.g. b4nk, ban:k, h77p5)."""
    def _fix_tok(m: re.Match[str]) -> str:
        tok = m.group(0).replace(":", "")
        if any(ch.isdigit() for ch in tok):
            # Keep standard data/money/code patterns intact if purely <digits><unit>
            if re.match(r"^(?:\d+(?:gb|mb|kb|tk|k|m|h|pm|am|st|nd|rd|th)|eid\d+|welcome\d+|flash\d+|deal\d+|winter\d+)$", tok):
                return tok
            return tok.translate(LEET_TABLE)
        return tok

    out = LEET_TOKEN_RE.sub(_fix_tok, clean_text)
    return REPEAT_RE.sub(r"\1", out)


def _is_noise_token(tok: str) -> bool:
    """Detect embedded random-character noise tokens like 'wkrjfejejrn' or 'qzxvbn'."""
    t = tok.strip(".,!?:;\"'()[]{}")
    if len(t) < 5 or not ASCII_ALPHA_RE.match(t):
        return False
    if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t):
        # Allow normal alphanumeric codes like '10gb', 'e10', 'tk500', 'p1n'
        if re.match(r"^(?:\d+[a-z]{1,3}|[a-z]{1,4}\d+|p1n)$", t):
            return False
        return len(t) >= 6
    if CONSONANT_CLUSTER_RE.search(t):
        return True
    vowels = sum(1 for c in t if c in "aeiou")
    if len(t) >= 7 and vowels / len(t) < 0.18:
        return True
    if len(t) >= 8 and len(set(t)) >= 6 and vowels / len(t) < 0.28 and not re.search(r"(tion|ment|ing|ness|able|ship|card|bank|link|free|cash|earn|work|send)", t):
        return True
    return False


def normalize_text(text: str) -> tuple[str, dict]:
    """Normalize text and return (clean_text, meta_features)."""
    if not text:
        return "", {"has_link": 0, "has_digits": 0, "emoji_count": 0, "noise_ratio": 1.0}

    s = unicodedata.normalize("NFKC", text)
    s = ZERO_WIDTH_RE.sub("", s)
    s = s.translate(LOOKALIKE_MAP)

    emojis = EMOJI_RE.findall(s)
    emoji_count = len(emojis)
    s = EMOJI_RE.sub(" ", s)

    has_link = 1 if URL_RE.search(s) else 0
    has_digits = 1 if DIGIT_RE.search(s) else 0

    s = s.lower()
    s = REPEAT_RE.sub(r"\1", s)
    s = SPACE_RE.sub(" ", s).strip()

    tokens = s.split()
    if tokens:
        noise_hits = sum(1 for tok in tokens if _is_noise_token(tok))
        noise_ratio = round(noise_hits / len(tokens), 4)
    else:
        noise_ratio = 1.0

    return s, {
        "has_link": has_link,
        "has_digits": has_digits,
        "emoji_count": emoji_count,
        "noise_ratio": noise_ratio,
    }
