"""LLM clients. The agent only needs ``complete(system, user) -> (text, tokens)``.

- ``GroqClient``: OpenAI-compatible chat endpoint, temperature 0, JSON mode.
  Reads ``GROQ_API_KEY`` from the environment or a local ``.env`` (never committed).
- ``CachedLLM``: response cache keyed by a hash of (model, prompt), so reruns and
  demos are deterministic and free.
- ``ScriptedLLM``: canned answers for tests (CI needs no API key).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from shagent import config


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> tuple[str, int]: ...


def api_key(name: str = "GROQ_API_KEY") -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = config.ROOT / ".env"
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                return value.strip().strip("\"'")
    return None


class GroqClient:
    url = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(
        self,
        model: str = "llama-3.3-70b-versatile",
        key: str | None = None,
        timeout: float = 60.0,
        retries: int = 2,
    ) -> None:
        self.model, self.timeout, self.retries = model, timeout, retries
        self.key = key or api_key()
        if not self.key:
            raise RuntimeError("GROQ_API_KEY is not set (environment or .env)")

    def complete(self, system: str, user: str) -> tuple[str, int]:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": 700,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        ).encode()
        req = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
                "User-Agent": "shagent/0.4",
            },
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"], data["usage"]["total_tokens"]
            except (urllib.error.URLError, TimeoutError, KeyError):
                if attempt == self.retries:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError("unreachable")


class CachedLLM:
    def __init__(self, inner: LLMClient, cache_dir: Path | None = None) -> None:
        self.inner, self.model = inner, inner.model
        self.dir = cache_dir or config.ROOT / "data" / "cache" / "llm"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0

    def complete(self, system: str, user: str) -> tuple[str, int]:
        key = hashlib.sha256(f"{self.model}\n{system}\n{user}".encode()).hexdigest()
        path = self.dir / f"{key}.json"
        if path.is_file():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["text"], 0
        text, tokens = self.inner.complete(system, user)
        path.write_text(json.dumps({"text": text, "tokens": tokens}), encoding="utf-8")
        return text, tokens


class ScriptedLLM:
    """Returns answers in order (or computed from the prompt by a callable)."""

    model = "scripted"

    def __init__(self, answers: list[str] | Callable[[str, str], str]) -> None:
        self.answers, self.calls = answers, []

    def complete(self, system: str, user: str) -> tuple[str, int]:
        self.calls.append(user)
        if callable(self.answers):
            text = self.answers(system, user)
        else:
            text = self.answers[min(len(self.calls), len(self.answers)) - 1]
        return text, (len(system) + len(user) + len(text)) // 4
