"""Tests for Phase 2 normalization/conversation and Phase 3 regex engine."""

import unittest

from src.features.regex_engine import predict_record
from src.preprocessing.conversation import parse_conversation
from src.preprocessing.normalize import normalize_text


class TestPhase2And3(unittest.TestCase):
    def test_normalize_adversarial_text(self) -> None:
        # Cyrillic homoglyphs + zero-width + repeated chars + emoji
        raw = "Gr\u200boup sаlаry \U0001f381 witttth PIIIN"
        clean, meta = normalize_text(raw)
        self.assertIn("group", clean)
        self.assertIn("salary", clean)
        self.assertIn("with", clean)
        self.assertIn("pin", clean)
        self.assertEqual(meta["emoji_count"], 1)

    def test_conversation_parsing(self) -> None:
        raw = "S: Hello ||| R: hi ||| S: send OTP now"
        joined, last, n = parse_conversation(raw)
        self.assertEqual(n, 3)
        self.assertIn("[m1] Hello", joined)
        self.assertEqual(last, "send OTP now")

    def test_regex_priority_and_legit_override(self) -> None:
        # Prize + OTP -> priority class 1
        c1, _ = normalize_text("Congratulations! You won 50000 taka. Share bKash OTP to claim")
        self.assertEqual(predict_record(c1)["label"], 1)

        # Genuine OTP warning -> class 0
        c0, _ = normalize_text("Your OTP is 482913. Do not share it with anyone.")
        self.assertEqual(predict_record(c0)["label"], 0)
        self.assertEqual(predict_record(c0)["techniques"], "NONE")
        self.assertEqual(predict_record(c0)["action"], 0)


if __name__ == "__main__":
    unittest.main()
