"""Phase 5.1-5.2: Pure-Python char_wb (2-5) + word (1-2) TF-IDF & meta features."""

import json
import math
import re
from collections import Counter
from pathlib import Path

from src.preprocessing.normalize import deleet_text

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
BANGLA_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
OTP_KW_RE = re.compile(r"\b(?:otp|p[i1l]n|password|cvv|nid)\b|(?:পিন|ওটিপি|এনআইডি)")
MONEY_KW_RE = re.compile(r"\b(?:tk|bdt|taka|fee|pay|cashback|deposit|invest|ferot)\b|(?:টাকা|চার্জ|ফেরত|আয়)")
URGENCY_KW_RE = re.compile(r"\b(?:urgent|expire|block|band|within\s*\d+|ekhoni|today\s*only|bipode)\b|(?:এখনই|আজই|বন্ধ)")


def extract_ngrams(text: str) -> list[str]:
    """Extract word 1-2 grams and char_wb 2-5 grams on de-leeted normalized text."""
    tokens = TOKEN_RE.findall(deleet_text(text.lower()))
    feats: list[str] = []

    # Word 1-grams and 2-grams
    for i, tok in enumerate(tokens):
        feats.append(f"w:{tok}")
        if i + 1 < len(tokens):
            feats.append(f"w2:{tok}_{tokens[i + 1]}")

    # char_wb 2..5 grams
    for tok in tokens:
        padded = f" {tok} "
        n = len(padded)
        for k in (2, 3, 4, 5):
            if n >= k:
                for j in range(n - k + 1):
                    feats.append(f"c{k}:{padded[j : j + k]}")
    return feats


def extract_meta_features(row: dict) -> dict[str, float]:
    """Extract normalized numeric meta features from a preprocessed row."""
    text = row.get("clean_text", "")
    text_len = len(text)
    bn_chars = len(BANGLA_CHAR_RE.findall(text))
    bn_ratio = (bn_chars / text_len) if text_len > 0 else 0.0
    num_msgs = float(row.get("num_messages", 1) or 1)
    return {
        "m:num_msgs": min(1.0, num_msgs / 12.0),
        "m:has_link": float(row.get("has_link", 0) or 0),
        "m:has_digits": float(row.get("has_digits", 0) or 0),
        "m:emoji": min(1.0, float(row.get("emoji_count", 0) or 0) / 5.0),
        "m:noise": float(row.get("noise_ratio", 0.0) or 0.0),
        "m:len": min(1.0, text_len / 500.0),
        "m:bn_ratio": bn_ratio,
        "m:kw_otp": 1.0 if OTP_KW_RE.search(text) else 0.0,
        "m:kw_money": 1.0 if MONEY_KW_RE.search(text) else 0.0,
        "m:kw_urgency": 1.0 if URGENCY_KW_RE.search(text) else 0.0,
    }


class TfidfVectorizerLite:
    """Zero-dependency TF-IDF vectorizer with sublinear TF and L2 normalization."""

    def __init__(self, max_features: int = 30000, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "TfidfVectorizerLite":
        df: Counter[str] = Counter()
        n_docs = len(texts)
        for text in texts:
            for term in set(extract_ngrams(text)):
                df[term] += 1

        eligible = [(term, cnt) for term, cnt in df.items() if cnt >= self.min_df]
        eligible.sort(key=lambda x: (-x[1], x[0]))
        if self.max_features:
            eligible = eligible[: self.max_features]

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + cnt)) + 1.0
            for term, cnt in eligible
        }
        return self

    def transform_row(self, text: str, meta: dict[str, float] | None = None) -> dict[str, float]:
        tf = Counter(t for t in extract_ngrams(text) if t in self.idf)
        vec: dict[str, float] = {}
        norm_sq = 0.0
        for term, count in tf.items():
            w = (1.0 + math.log(count)) * self.idf[term]
            vec[term] = w
            norm_sq += w * w
        if norm_sq > 0.0:
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for term in vec:
                vec[term] *= inv_norm
        if meta:
            vec.update(meta)
        return vec

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"max_features": self.max_features, "min_df": self.min_df, "idf": self.idf}, f)

    @classmethod
    def load(cls, path: Path) -> "TfidfVectorizerLite":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        obj = cls(max_features=d["max_features"], min_df=d["min_df"])
        obj.idf = d["idf"]
        return obj
