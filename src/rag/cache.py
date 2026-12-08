"""Disk cache for LLM responses, keyed by a hash of the request.  Owner: [C]

One JSON file per request under ``LLM_CACHE_DIR`` (default ``.cache/llm/``):
    {"key": ..., "request": {...}, "response": "..."}
The key covers provider, model, temperature, max_tokens and the full prompt, so
switching provider/model never returns a stale answer. Re-running an
experiment therefore makes zero API calls for prompts already seen.

Usage:
    python -m src.rag.cache --stats
    python -m src.rag.cache --clear
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from src.common.io import ROOT

DEFAULT_CACHE_DIR = ROOT / ".cache/llm"


def cache_dir() -> Path:
    """Directory from env LLM_CACHE_DIR (read at call time so tests can override)."""
    return Path(os.getenv("LLM_CACHE_DIR", str(DEFAULT_CACHE_DIR)))


def make_key(request: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the request dict."""
    blob = json.dumps(request, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _path(key: str) -> Path:
    return cache_dir() / key[:2] / f"{key}.json"


def get(key: str) -> str | None:
    """Return the cached response text, or None on a miss / unreadable file."""
    path = _path(key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))["response"]
    except (json.JSONDecodeError, KeyError):
        return None


def put(key: str, request: dict[str, Any], response: str) -> None:
    """Store a response atomically (write temp file then rename)."""
    path = _path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({"key": key, "request": request, "response": response}, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def stats() -> dict[str, Any]:
    """Number of cached entries and total size in bytes."""
    files = list(cache_dir().glob("*/*.json"))
    return {"dir": str(cache_dir()), "entries": len(files), "bytes": sum(f.stat().st_size for f in files)}


def clear() -> int:
    """Delete all cached entries; returns how many were removed."""
    files = list(cache_dir().glob("*/*.json"))
    for f in files:
        f.unlink()
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or clear the LLM cache.")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()
    if args.clear:
        print(f"removed {clear()} entries")
    print(json.dumps(stats(), indent=2))


if __name__ == "__main__":
    main()
