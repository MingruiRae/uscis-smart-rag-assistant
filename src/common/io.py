"""JSONL helpers and default paths used by every module."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]

# Defaults point at the fake sample data so every module runs before the real
# corpus exists. Override with CLI flags or CHUNKS_PATH / EVAL_PATH in .env.
DEFAULT_CHUNKS = Path(os.getenv("CHUNKS_PATH", ROOT / "data/sample/chunks.jsonl"))
DEFAULT_EVAL = Path(os.getenv("EVAL_PATH", ROOT / "data/sample/eval_set.jsonl"))
RESULTS_DIR = ROOT / "results"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts (blank lines are skipped)."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write records to JSONL (UTF-8, one object per line). Returns row count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_chunks(path: str | Path = DEFAULT_CHUNKS) -> list[dict[str, Any]]:
    """Load chunks.jsonl as an ordered list (order defines index positions)."""
    return read_jsonl(path)


def chunk_lookup(chunks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map chunk_id -> chunk record. Retrievers only return ids; use this to get url/text."""
    return {c["chunk_id"]: c for c in chunks}
