"""One chat() call for every LLM step, whichever provider LLM_PROVIDER names.

ollama  local server, /api/chat
groq    hosted, OpenAI-compatible endpoint
gemini  hosted, Google's OpenAI-compatible endpoint
none    no LLM; every call raises LLMUnavailable so callers mark the step skipped

All three providers go through plain HTTP with the same timeout and retry
policy, so a caller never needs to know which one is active.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from config.settings import settings

log = logging.getLogger(__name__)

PROVIDERS = ("ollama", "groq", "gemini", "none")
OPENAI_COMPATIBLE_URLS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
}
# Worth one more try: rate limits, server hiccups, dropped connections.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# A traced agent run sets this to a list; every call made inside the run is appended to it.
call_collector: ContextVar[list | None] = ContextVar("llm_call_collector", default=None)
# A run's remaining LLM calls, e.g. {"limit": 12, "used": 0}. None means no budget.
call_budget: ContextVar[dict | None] = ContextVar("llm_call_budget", default=None)


class LLMUnavailable(RuntimeError):
    """The step can't use an LLM right now. The message says why, in words a user can act on."""


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float
    cached: bool = False


def active_provider() -> str:
    provider = settings.llm_provider.lower().strip()
    if provider not in PROVIDERS:
        raise LLMUnavailable(f"LLM_PROVIDER={provider!r} is not one of {', '.join(PROVIDERS)}.")
    return provider


def model_name(provider: str | None = None) -> str:
    provider = provider or active_provider()
    return {"ollama": settings.ollama_model, "groq": settings.groq_model,
            "gemini": settings.gemini_model, "none": "none"}[provider]


def chat(messages: list[dict], *, purpose: str, json_mode: bool = False, temperature: float = 0.0,
         num_ctx: int | None = None, timeout_s: float | None = None) -> LLMResponse:
    """Send one chat request to the active provider, with retries. Raises LLMUnavailable on failure."""
    provider = active_provider()
    if provider == "none":
        raise LLMUnavailable("LLM steps are turned off (LLM_PROVIDER=none).")
    key = _cache_key(provider, messages, json_mode, temperature)
    if key:
        hit = _cache_read(key)
        if hit is not None:
            response = LLMResponse(**{**hit, "latency_ms": 0.0, "cost_usd": 0.0, "cached": True})
            _record(purpose, provider, response, time.perf_counter(), ok=True)
            return response
    budget = call_budget.get()
    if budget is not None:
        if budget["used"] >= budget["limit"]:
            raise LLMUnavailable(f"This run's budget of {budget['limit']} LLM calls is used up.")
        budget["used"] += 1
    timeout = timeout_s or settings.llm_timeout_s
    attempts = max(1, settings.llm_max_attempts)
    last_error = "unknown error"
    for attempt in range(1, attempts + 1):
        started = time.perf_counter()
        try:
            if provider == "ollama":
                text, p_tok, c_tok = _ollama(messages, json_mode, temperature, num_ctx, timeout)
            else:
                text, p_tok, c_tok = _openai_compatible(provider, messages, json_mode, temperature, timeout)
        except _Retryable as exc:
            last_error = str(exc)
            log.warning("%s call for %s failed (attempt %d/%d): %s", provider, purpose, attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(settings.llm_retry_wait_s * attempt)
            continue
        except LLMUnavailable as exc:
            _record(purpose, provider, None, started, ok=False, error=str(exc))
            raise
        response = LLMResponse(text=text, provider=provider, model=model_name(provider),
                               latency_ms=round((time.perf_counter() - started) * 1000, 1),
                               prompt_tokens=p_tok, completion_tokens=c_tok, cost_usd=_cost(p_tok, c_tok))
        _record(purpose, provider, response, started, ok=True)
        if key:
            _cache_write(key, asdict(response))
        return response
    message = f"{provider} did not answer after {attempts} attempts ({last_error})."
    _record(purpose, provider, None, started, ok=False, error=message)
    raise LLMUnavailable(message)


class _Retryable(Exception):
    pass


def _cache_key(provider, messages, json_mode, temperature):
    # Only deterministic requests are worth caching; a sampled answer should be re-sampled.
    if not settings.llm_cache_enabled or temperature != 0:
        return None
    blob = json.dumps([provider, model_name(provider), messages, json_mode], sort_keys=True)
    return "llm:" + hashlib.sha256(blob.encode()).hexdigest()


def _cache_read(key):
    from data_collection.provider_cache import _read
    hit = _read(key)
    if hit and time.time() - hit[0] < settings.llm_cache_ttl_s:
        return hit[1]
    return None


def _cache_write(key, value):
    from data_collection.provider_cache import _write
    try:
        _write(key, value)
    except Exception as exc:  # noqa: BLE001 - a cache write must never fail the call
        log.warning("Couldn't cache LLM response: %s", exc)


def _ollama(messages, json_mode, temperature, num_ctx, timeout):
    body = {"model": settings.ollama_model, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": temperature, "num_ctx": num_ctx or settings.ollama_num_ctx},
            "keep_alive": settings.ollama_keep_alive}
    if json_mode:
        body["format"] = "json"
    url = settings.ollama_host.rstrip("/") + "/api/chat"
    data = _post(url, body, {}, timeout, "Ollama", f"Is Ollama running at {settings.ollama_host}?")
    try:
        return data["message"]["content"], data.get("prompt_eval_count"), data.get("eval_count")
    except (KeyError, TypeError):
        raise _Retryable("Ollama returned a response without a message")


def _openai_compatible(provider, messages, json_mode, temperature, timeout):
    key = settings.groq_api_key if provider == "groq" else settings.gemini_api_key
    if not key:
        env = "GROQ_API_KEY" if provider == "groq" else "GEMINI_API_KEY"
        raise LLMUnavailable(f"LLM_PROVIDER={provider} but {env} is empty. Add the key, or set LLM_PROVIDER=none.")
    body = {"model": model_name(provider), "messages": messages, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = _post(OPENAI_COMPATIBLE_URLS[provider], body, {"Authorization": f"Bearer {key}"}, timeout,
                 provider.capitalize(), "Check the network or the provider's status page.")
    try:
        usage = data.get("usage") or {}
        return (data["choices"][0]["message"]["content"] or "",
                usage.get("prompt_tokens"), usage.get("completion_tokens"))
    except (KeyError, IndexError, TypeError):
        raise _Retryable(f"{provider} returned a response without choices")


def _post(url, body, headers, timeout, label, hint):
    try:
        response = requests.post(url, json=body, headers=headers, timeout=(5, timeout))
    except requests.Timeout:
        raise _Retryable(f"{label} timed out after {timeout:.0f} s")
    except requests.ConnectionError:
        raise _Retryable(f"couldn't reach {label}. {hint}")
    if response.status_code in RETRYABLE_STATUS:
        raise _Retryable(f"{label} returned HTTP {response.status_code}")
    if response.status_code in (401, 403):
        raise LLMUnavailable(f"{label} rejected the API key (HTTP {response.status_code}). Rotate the key or set LLM_PROVIDER=none.")
    if response.status_code == 404:
        raise LLMUnavailable(f"{label} doesn't know model '{body.get('model')}' (HTTP 404). Pull it or change the model setting.")
    if response.status_code >= 400:
        raise LLMUnavailable(f"{label} refused the request (HTTP {response.status_code}): {response.text[:200]}")
    try:
        return response.json()
    except ValueError:
        raise _Retryable(f"{label} returned a body that isn't JSON")


def _cost(prompt_tokens, completion_tokens):
    # Prices come from env so I never hard-code a number that goes stale; free tiers bill $0.
    return round(((prompt_tokens or 0) * settings.llm_price_in_per_1m
                  + (completion_tokens or 0) * settings.llm_price_out_per_1m) / 1e6, 6)


def _record(purpose, provider, response: LLMResponse | None, started, ok, error=None):
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "purpose": purpose, "provider": provider, "ok": ok}
    if response:
        entry.update({k: v for k, v in asdict(response).items() if k != "text"})
    else:
        entry.update({"model": model_name(provider), "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                      "error": error})
    collector = call_collector.get()
    if collector is not None:
        collector.append(entry)
    if settings.llm_call_log:
        try:
            path = Path(settings.llm_call_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        except OSError as exc:
            log.warning("Couldn't write LLM call log %s: %s", settings.llm_call_log, exc)
