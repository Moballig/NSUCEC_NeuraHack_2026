"""Tests for the Groq -> OpenRouter -> Gemini LLM fallback chain."""

import json
import unittest
import urllib.error
from unittest import mock

from src.utils import groq_client


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self._body = json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]}).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class TestLLMFallback(unittest.TestCase):
    def setUp(self) -> None:
        groq_client.load_dotenv()
        self.messages = [{"role": "user", "content": "hi"}]

    def _patched(self, responder):
        return mock.patch.object(groq_client.urllib.request, "urlopen", responder)

    def test_groq_success_skips_fallbacks(self) -> None:
        calls: list[str] = []

        def responder(req, timeout=None):
            calls.append(req.full_url)
            return _FakeResponse("groq-content")

        with self._patched(responder):
            out = groq_client.chat_completion(self.messages, max_retries=1, timeout=5)
        self.assertEqual(out, "groq-content")
        self.assertEqual(len(calls), 1)
        self.assertIn("api.groq.com", calls[0])

    def test_groq_failure_falls_back_to_openrouter(self) -> None:
        calls: list[str] = []

        def responder(req, timeout=None):
            calls.append(req.full_url)
            if "api.groq.com" in req.full_url:
                raise urllib.error.URLError("groq down")
            return _FakeResponse("fallback-content")

        with self._patched(responder):
            out = groq_client.chat_completion(self.messages, max_retries=1, timeout=5)
        self.assertEqual(out, "fallback-content")
        self.assertTrue(any("api.groq.com" in u for u in calls))
        self.assertTrue(any("openrouter.ai" in u for u in calls))

    def test_openrouter_failure_falls_back_to_gemini(self) -> None:
        calls: list[str] = []

        def responder(req, timeout=None):
            calls.append(req.full_url)
            if "openrouter.ai" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 502, "bad", {}, None)
            if "api.groq.com" in req.full_url:
                raise urllib.error.URLError("groq down")
            return _FakeResponse("gemini-content")

        with self._patched(responder):
            out = groq_client.chat_completion(self.messages, max_retries=1, timeout=5)
        self.assertEqual(out, "gemini-content")
        self.assertTrue(any("generativelanguage.googleapis.com" in u for u in calls))

    def test_all_providers_fail_raises_combined_error(self) -> None:
        def responder(req, timeout=None):
            raise urllib.error.URLError("everything down")

        with self._patched(responder):
            with self.assertRaises(RuntimeError) as ctx:
                groq_client.chat_completion(self.messages, max_retries=1, timeout=5)
        message = str(ctx.exception)
        self.assertIn("Groq:", message)
        self.assertIn("Fallbacks:", message)
        self.assertIn("OpenRouter", message)

    def test_json_mode_retry_drops_unsupported_response_format(self) -> None:
        seen: list[dict] = []

        def responder(req, timeout=None):
            payload = json.loads(req.data.decode("utf-8"))
            seen.append(payload)
            if "openrouter.ai" in req.full_url:
                if "response_format" in payload:
                    raise urllib.error.HTTPError(req.full_url, 400, "unsupported", {}, None)
                return _FakeResponse("json-ok")
            raise urllib.error.URLError("groq down")

        with self._patched(responder):
            out = groq_client.chat_completion(self.messages, json_mode=True, max_retries=1, timeout=5)
        self.assertEqual(out, "json-ok")
        self.assertIn("response_format", seen[1])
        self.assertNotIn("response_format", seen[-1])


if __name__ == "__main__":
    unittest.main()
