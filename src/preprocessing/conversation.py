"""Phase 2.2: Conversation parsing for ||| delimited multi-message records."""

import re

SPEAKER_PREFIX_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*(?:[A-Za-z0-9_.\- ]{1,20}:)?|(?:[A-Za-z]{1,2}|Caller|You|Sender|Receiver):)\s*",
    re.IGNORECASE,
)


def parse_conversation(text: str) -> tuple[str, str, int]:
    """Split on |||, strip speaker prefixes on multi-msg convs, return (joined, last, n)."""
    if not text:
        return "", "", 0
    raw_msgs = [m.strip() for m in text.split("|||") if m.strip()]
    if not raw_msgs:
        return "", "", 0

    is_conv = len(raw_msgs) > 1
    cleaned_msgs = []
    for idx, msg in enumerate(raw_msgs, start=1):
        stripped = SPEAKER_PREFIX_RE.sub("", msg).strip() if is_conv else msg
        cleaned_msgs.append(f"[m{idx}] {stripped if stripped else msg}")

    last_raw = (SPEAKER_PREFIX_RE.sub("", raw_msgs[-1]).strip() if is_conv else raw_msgs[-1]) or raw_msgs[-1]
    return " ".join(cleaned_msgs), last_raw, len(raw_msgs)
