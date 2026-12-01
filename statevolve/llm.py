"""Minimal OpenAI-compatible LLM client used by the optional LLM policy.

The client deliberately uses only the standard library so the pilot stays
installable in a bare Python environment.  Numbers are never produced here:
the LLM only returns a JSON decision, and the caller validates it against the
allowed action space.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class LLMError(RuntimeError):
    """Raised when the LLM endpoint fails or returns unusable content."""


def load_dotenv(path: str | Path = ".env") -> bool:
    """Load KEY=VALUE lines without overwriting existing environment vars.

    Returns True when a file was found.  This keeps the classroom workflow
    simple (paste the key into ``.env``) without adding a python-dotenv
    dependency.  ``.env`` is git-ignored.
    """
    env_path = Path(path)
    if not env_path.exists():
        return False
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    return True


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    timeout_s: int = 60
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "LLMConfig":
        key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
        if os.getenv("DEEPSEEK_API_KEY"):
            base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
            model = os.getenv("STATEVOLVE_MODEL") or os.getenv("STATHUNT_MODEL") or "deepseek-chat"
        else:
            base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
            model = os.getenv("STATEVOLVE_MODEL") or os.getenv("STATHUNT_MODEL") or "gpt-4o-mini"
        return cls(api_key=key, base_url=base, model=model)


class LLMClient:
    """Tiny chat-completions client with JSON extraction and retries."""

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise LLMError("No API key found. Set DEEPSEEK_API_KEY or OPENAI_API_KEY.")
        self.config = config

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"LLM connection failed: {exc.reason}") from exc

    def complete_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> dict[str, Any]:
        base_payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        last_error: Exception | None = None
        # Prefer JSON mode, but fall back to a plain completion for providers
        # that do not implement response_format.
        for json_mode in (True, False):
            payload = dict(base_payload)
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            for attempt in range(self.config.max_retries + 1):
                try:
                    data = self._post(payload)
                    content = data["choices"][0]["message"]["content"]
                    return _extract_json(content)
                except (LLMError, KeyError, IndexError, TypeError, ValueError) as exc:
                    last_error = exc
                    if attempt < self.config.max_retries:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
        raise LLMError(f"LLM did not return usable JSON: {last_error}")


def _extract_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a possibly fenced response."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("JSON root must be an object")
    return value


class MockLLM:
    """Deterministic stand-in used by unit tests and offline demos."""

    def __init__(self, responses: list[dict[str, Any]]):
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str, temperature: float = 0.2) -> dict[str, Any]:
        self.calls.append((system, user))
        if not self._responses:
            raise LLMError("mock exhausted")
        return self._responses.pop(0)
