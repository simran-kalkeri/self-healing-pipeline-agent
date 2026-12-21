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


DEFAULT_MODEL = "openai/gpt-oss-120b"  # override with GROQ_MODEL in .env


class RateLimited(RuntimeError):
    """The provider's rate limit did not clear in time (e.g. a daily token cap)."""


def _retry_after(value: str | None) -> float:
    try:
        return min(max(float(value), 1.0), 600.0)
    except (TypeError, ValueError):
        return 20.0


GROQ_URL = "https://api.groq.com/openai/v1"


class GroqClient:
    """Groq, or any OpenAI-compatible server when ``LLM_BASE_URL`` is set (e.g. a local
    model at ``http://127.0.0.1:11434/v1``). The Groq key is never sent to another host."""

    def __init__(
        self,
        model: str | None = None,
        key: str | None = None,
        timeout: float | None = None,
        retries: int = 2,
        max_wait: float = 900.0,
    ) -> None:
        self.model = model or api_key("GROQ_MODEL") or DEFAULT_MODEL
        base = (api_key("LLM_BASE_URL") or GROQ_URL).rstrip("/")
        self.url = f"{base}/chat/completions"
        local = base != GROQ_URL
        self.timeout = timeout or (600.0 if local else 60.0)
        self.retries = retries
        self.max_tokens = 10000 if local else 4000  # Groq's free tier: 8000 tokens a minute
        self.max_wait = max_wait  # total seconds to wait out rate limits per call
        self.key = key or (api_key("LLM_API_KEY") or "local" if local else api_key())
        if not self.key:
            raise RuntimeError("GROQ_API_KEY is not set (environment or .env)")

    def complete(self, system: str, user: str) -> tuple[str, int]:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": self.max_tokens,  # reasoning models spend part of it thinking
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
        attempt = waited = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                return data["choices"][0]["message"]["content"], data["usage"]["total_tokens"]
            except urllib.error.HTTPError as exc:
                if exc.code != 429:  # rate limit: wait as long as the server asks
                    if attempt >= self.retries:
                        raise
                    attempt += 1
                    time.sleep(2**attempt)
                    continue
                delay = _retry_after(exc.headers.get("retry-after"))
                if waited + delay > self.max_wait:
                    raise RateLimited(f"Groq rate limit, retry after {delay:.0f}s") from exc
                waited += delay
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, KeyError):
                if attempt >= self.retries:
                    raise
                attempt += 1
                time.sleep(2**attempt)


class PatientLLM:
    """For the service: a rate limit counts as an outage, so the rules take over.

    The benchmark must not use this: there an LLM run may not become a rules run."""

    def __init__(self, inner: LLMClient) -> None:
        self.inner, self.model = inner, inner.model

    def complete(self, system: str, user: str) -> tuple[str, int]:
        try:
            return self.inner.complete(system, user)
        except RateLimited as exc:
            raise ConnectionError(str(exc)) from exc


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
