"""Minimal Groq API client using Python standard library (zero external deps)."""

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from src.utils.constants import ROOT_DIR

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env into os.environ without overwriting existing vars."""
    path = env_path or (ROOT_DIR / ".env")
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


def chat_completion(
    messages: list[dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    json_mode: bool = False,
    max_retries: int = 6,
    timeout: int = 60,
) -> str:
    """Call Groq chat completions API and return assistant content text."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not found in environment or .env")

    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "ScamShieldBD/1.0",
    }

    for attempt in range(max_retries):
        req = urllib.request.Request(GROQ_CHAT_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503) and attempt < max_retries - 1:
                retry_hdr = e.headers.get("retry-after") if e.headers else None
                m = re.search(r"try again in\s+([0-9.]+)s", err_body)
                if retry_hdr and retry_hdr.replace(".", "", 1).isdigit():
                    wait = float(retry_hdr) + 1.5
                elif m:
                    wait = float(m.group(1)) + 1.5
                else:
                    wait = 6.0 * (attempt + 1)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Groq HTTP {e.code}: {err_body}") from e
        except urllib.error.URLError as e:
            if attempt < max_retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Groq network error: {e.reason}") from e

    raise RuntimeError("Groq API retries exhausted")
