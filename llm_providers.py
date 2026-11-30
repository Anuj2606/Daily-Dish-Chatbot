"""
Language-model providers behind one small interface, so the RAG code never depends on a vendor.

    provider.generate(system, user, schema=None, ...) -> LLMResult      (never raises for a provider problem)

Providers
    GeminiProvider   Google Gemini over HTTPS (stdlib only; free tier works). Key in GEMINI_API_KEY.
    ScriptedProvider tests and demos: returns prepared replies, records every prompt it was given.

Environment (get_llm_provider)
    DAILY_DISH_RAG unset / 0   -> None (RAG is off)
    DAILY_DISH_RAG=1 + GEMINI_API_KEY -> GeminiProvider; model from RAG_MODEL (default below), RAG_API_BASE for a proxy / test server.

Free-tier facts that shape the design (check the current terms before relying on them)
    * low requests-per-minute and per-day limits -> RateLimiter + a response cache in rag_answer.py + extractive fallback
    * inputs may be used by the provider to improve its products -> rag_answer.py sends ONLY the (redacted) question and
      the retrieved restaurant text, never names, phone numbers or booking details
"""

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

DEFAULT_MODEL = "gemini-2.5-flash"          # override with RAG_MODEL; model names change, so this is configuration, not code
DEFAULT_API_BASE = "https://generativelanguage.googleapis.com"


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    error: str = ""
    permanent: bool = False         # True: retrying the same request cannot help (bad key, bad request)
    blocked: bool = False           # the provider refused to answer (safety filter)
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0


class RateLimiter:
    """At most `max_calls` per `per_seconds` (sliding window). `try_acquire` never waits: over the limit we fall back instead."""

    def __init__(self, max_calls=8, per_seconds=60.0, clock=time.monotonic):
        self.max_calls, self.per_seconds, self.clock = max_calls, per_seconds, clock
        self._stamps, self._lock = [], threading.Lock()

    def try_acquire(self):
        now = self.clock()
        with self._lock:
            self._stamps = [t for t in self._stamps if now - t < self.per_seconds]
            if len(self._stamps) >= self.max_calls:
                return False
            self._stamps.append(now)
            return True


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key, model=DEFAULT_MODEL, api_base=DEFAULT_API_BASE, timeout=15, thinking_budget=0):
        self.api_key, self.model, self.api_base, self.timeout = api_key, model, api_base.rstrip("/"), timeout
        self.thinking_budget = thinking_budget      # 0 = no hidden reasoning tokens (they would eat the output budget); None = model default

    def _body(self, system, user, schema, temperature, max_tokens, compat):
        config = {"temperature": temperature, "maxOutputTokens": max_tokens}
        if schema is not None:
            config["responseMimeType"] = "application/json"
            if not compat:                           # compat mode: ask for JSON in the prompt only
                config["responseSchema"] = schema
        if self.thinking_budget is not None and not compat:
            config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": config}

    def _post(self, body):
        url = f"{self.api_base}/v1beta/models/{urllib.parse.quote(self.model)}:generateContent"
        request = urllib.request.Request(
            url, data=json.dumps(body).encode(), method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode() or "{}")

    def generate(self, system, user, schema=None, temperature=0.2, max_tokens=400):
        started = time.perf_counter()
        result = self._generate(system, user, schema, temperature, max_tokens, compat=False)
        if not result.ok and result.permanent and "HTTP 400" in result.error:
            # Some models reject the structured-output or thinking options: retry once with the plain request.
            retry = self._generate(system, user, schema, temperature, max_tokens, compat=True)
            if retry.ok:
                result = retry
        result.latency_ms = (time.perf_counter() - started) * 1000
        return result

    def _generate(self, system, user, schema, temperature, max_tokens, compat):
        try:
            data = self._post(self._body(system, user, schema, temperature, max_tokens, compat))
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = " " + json.loads(error.read().decode() or "{}").get("error", {}).get("message", "")[:160]
            except ValueError:
                pass
            # 4xx (bad key, bad request) cannot be fixed by retrying; 429 and 5xx can.
            permanent = 400 <= error.code < 500 and error.code != 429
            return LLMResult(ok=False, error=f"HTTP {error.code}{detail}", permanent=permanent)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return LLMResult(ok=False, error=f"{type(error).__name__}: {str(error)[:120]}")
        except ValueError as error:                 # the body was not JSON
            return LLMResult(ok=False, error=f"unreadable response: {str(error)[:80]}")

        feedback = data.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            return LLMResult(ok=False, blocked=True, permanent=True, error=f"blocked: {feedback['blockReason']}")
        candidates = data.get("candidates") or []
        if not candidates:
            return LLMResult(ok=False, error="no candidates in the response")
        candidate = candidates[0]
        finish = candidate.get("finishReason", "")
        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought"))
        if finish in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            return LLMResult(ok=False, blocked=True, permanent=True, error=f"blocked: {finish}")
        if finish == "MAX_TOKENS":                  # a truncated JSON answer is not an answer
            return LLMResult(ok=False, error="output truncated (MAX_TOKENS)")
        if not text.strip():
            return LLMResult(ok=False, error="empty response")
        usage = data.get("usageMetadata") or {}
        return LLMResult(ok=True, text=text, usage={"prompt_tokens": usage.get("promptTokenCount"),
                                                    "output_tokens": usage.get("candidatesTokenCount")})


class ScriptedProvider:
    """Replies in order (strings, LLMResult objects, or exceptions to raise); remembers every call. For tests and demos."""

    name = "scripted"

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, system, user, schema=None, temperature=0.2, max_tokens=400):
        self.calls.append({"system": system, "user": user, "schema": schema})
        reply = self.replies.pop(0) if self.replies else LLMResult(ok=False, error="no scripted reply")
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, LLMResult) else LLMResult(ok=True, text=reply)


def get_llm_provider(environ=None):
    """The configured provider, or None when RAG is off or the key is missing."""
    environ = os.environ if environ is None else environ
    if (environ.get("DAILY_DISH_RAG") or "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    key = (environ.get("GEMINI_API_KEY") or environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        return None
    budget = environ.get("RAG_THINKING_BUDGET")
    return GeminiProvider(key, model=environ.get("RAG_MODEL") or DEFAULT_MODEL,
                          api_base=environ.get("RAG_API_BASE") or DEFAULT_API_BASE,
                          thinking_budget=int(budget) if budget not in (None, "") else 0)
