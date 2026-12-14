"""Swappable LLM access via an OpenAI-compatible client.  Owner: [C]

The ONLY public function is :func:`generate`. Every other module must call it
as ``from src.rag import llm; llm.generate(prompt)`` (module attribute access),
so tests can monkeypatch ``src.rag.llm.generate`` in one place.

Configuration (.env, read at call time):
    LLM_PROVIDER     gemini | groq                      (default: gemini)
    LLM_API_KEY      key for the chosen provider        (or GEMINI_API_KEY / GROQ_API_KEY)
    LLM_MODEL        override the provider's default model
    LLM_BASE_URL     override the provider's base URL
    LLM_MAX_RETRIES  retries on rate limit / server errors (default 6)
    LLM_MIN_INTERVAL minimum seconds between API calls  (default 0)
    LLM_CACHE_DIR    see cache.py

Usage:
    python -m src.rag.llm --prompt "Say hello in one word."
"""

from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass

from dotenv import load_dotenv

from src.rag import cache

load_dotenv()

# Defaults checked against the providers' model/deprecation pages on 2026-12-12:
#   gemini-2.5-flash was shut down 2026-12-01; gemini-3.8-flash is stable and free-tier.
#   Groq retired llama-3.3-70b-versatile for free/dev tiers on 2026-08-16;
#   openai/gpt-oss-120b is its recommended production replacement (a reasoning model).
# ``extra_body`` holds provider-specific request fields sent verbatim.
PROVIDERS: dict[str, dict] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-3.8-flash",
        "key_env": "GEMINI_API_KEY",
        # Gemini 3.x thinks by default and thinking tokens count against max_tokens,
        # which truncated JSON outputs at 1024; keep thinking short.
        "extra_body": {"reasoning_effort": "low"},
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "key_env": "GROQ_API_KEY",
        # gpt-oss reasons before answering; keep reasoning short so it does not use up
        # max_tokens, and drop the separate reasoning field from the response.
        "extra_body": {"reasoning_effort": "low", "include_reasoning": False},
    },
}

_BASE_DELAY = 2.0
_MAX_DELAY = 60.0
_rng = random.Random(0)  # seeded jitter -> reproducible retry schedule
_last_call = 0.0


@dataclass(frozen=True)
class _Config:
    provider: str
    base_url: str
    model: str
    api_key: str
    max_retries: int
    min_interval: float
    extra_body: tuple = ()  # sorted (key, value) pairs, hashable for the frozen dataclass


def _config() -> _Config:
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}, got '{provider}'")
    preset = PROVIDERS[provider]
    api_key = os.getenv("LLM_API_KEY") or os.getenv(preset["key_env"]) or ""
    return _Config(
        provider=provider,
        base_url=os.getenv("LLM_BASE_URL") or preset["base_url"],
        model=os.getenv("LLM_MODEL") or preset["model"],
        api_key=api_key,
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "6")),
        min_interval=float(os.getenv("LLM_MIN_INTERVAL", "0")),
        # provider extras only apply to the provider's default model
        extra_body=() if os.getenv("LLM_MODEL") else tuple(sorted(preset.get("extra_body", {}).items())),
    )


def _get_client(cfg: _Config):
    """Create the OpenAI-compatible client (patched out in tests)."""
    from openai import OpenAI

    if not cfg.api_key:
        raise RuntimeError(
            f"No API key for provider '{cfg.provider}'. Set LLM_API_KEY "
            f"(or {PROVIDERS[cfg.provider]['key_env']}) in .env - see .env.example."
        )
    return OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, max_retries=0)


def _retry_delay(attempt: int, exc: Exception) -> float:
    """Honor Retry-After if the server sent one, else exponential backoff + jitter."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or {}
    retry_after = headers.get("retry-after") if hasattr(headers, "get") else None
    if retry_after:
        try:
            return min(float(retry_after), _MAX_DELAY)
        except ValueError:
            pass
    return min(_BASE_DELAY * 2**attempt, _MAX_DELAY) + _rng.uniform(0, 1)


def _is_retryable(exc: Exception) -> bool:
    import openai

    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError)):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


def _throttle(min_interval: float) -> None:
    global _last_call
    wait = _last_call + min_interval - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def generate(prompt: str, *, temperature: float = 0.0, max_tokens: int = 2048, use_cache: bool = True) -> str:
    """Return the model's text completion for ``prompt``.

    Results are cached on disk by a hash of (provider, model, temperature,
    max_tokens, prompt); a cache hit makes no API call. Rate-limit (429),
    connection and 5xx errors are retried with exponential backoff. A reply cut
    off at ``max_tokens`` (finish_reason "length") is returned with a warning but
    NOT cached, so a re-run can retry it.
    """
    cfg = _config()
    request = {
        "provider": cfg.provider,
        "model": cfg.model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt": prompt,
    }
    if cfg.extra_body:
        request["extra_body"] = dict(cfg.extra_body)
    key = cache.make_key(request)
    if use_cache:
        hit = cache.get(key)
        if hit is not None:
            return hit

    client = _get_client(cfg)
    for attempt in range(cfg.max_retries + 1):
        _throttle(cfg.min_interval)
        try:
            resp = client.chat.completions.create(
                model=cfg.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                **({"extra_body": dict(cfg.extra_body)} if cfg.extra_body else {}),
            )
            break
        except Exception as exc:  # noqa: BLE001 - filtered by _is_retryable
            if attempt >= cfg.max_retries or not _is_retryable(exc):
                raise
            delay = _retry_delay(attempt, exc)
            print(f"[llm] {type(exc).__name__}; retry {attempt + 1}/{cfg.max_retries} in {delay:.1f}s")
            time.sleep(delay)

    choice = resp.choices[0]
    text = choice.message.content or ""
    if getattr(choice, "finish_reason", None) == "length":
        print(f"[llm] WARNING: reply truncated at max_tokens={max_tokens}; not cached")
        return text
    if use_cache:
        cache.put(key, request, text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Send one prompt to the configured LLM.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    cfg = _config()
    print(f"[llm] provider={cfg.provider} model={cfg.model}")
    print(generate(args.prompt, use_cache=not args.no_cache))


if __name__ == "__main__":
    main()
