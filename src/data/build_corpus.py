"""Build the I-485 / I-765 corpus -> data/processed/chunks.jsonl.  Owner: [A]

Steps:
  1. Load the HF dataset ``0xrphl/USCIS-knowledge-base-full-website``, ``content``
     subset ONLY (never the ``embeddings`` subset). Cache it to data/raw/content.parquet.
  2. clean.clean(...)  (normalize URL, dedup, strip nav header, drop short chunks)
  3. Filter:
       * core set   -- URL or title contains one of CORE_KEYWORDS, plus Policy
                       Manual sections on adjustment of status / employment authorization
       * candidate set -- chunk text mentions I-485 / I-765 (CANDIDATE_PATTERN)
     Print both counts, then choose the final scope with --scope (target: a few thousand chunks).
     ``immigration_category`` is 93% "General" -- do NOT filter on it.
  4. Print stats: raw rows, rows after dedup, pages and chunks after filter,
     document_type distribution, top-30 URL paths, 10 random titles.
  5. Write chunks.jsonl ({chunk_id, doc_id, title, url, section, text}) and
     metadata.json (snapshot date range from created_at / last_updated, counts, args).

Usage:
    python -m src.data.build_corpus --scope core --out data/processed/chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.common.io import ROOT, write_jsonl
from src.common.schema import validate_chunk
from src.common.seed import DEFAULT_SEED, set_seed
from src.data import clean as cleaning

HF_DATASET = "0xrphl/USCIS-knowledge-base-full-website"
HF_SUBSET = "content"
RAW_PATH = ROOT / "data/raw/content.parquet"

CORE_KEYWORDS: tuple[str, ...] = (
    "i-485",
    "i-765",
    "adjustment-of-status",
    "employment-authorization",
    "green-card",
)
# TODO [A]: confirm exact Policy Manual URL paths (e.g. /policy-manual/volume-7-part-a ...,
# /policy-manual/volume-10 ...) after looking at the top URL paths.
POLICY_MANUAL_PATTERNS: tuple[str, ...] = ()

CANDIDATE_PATTERN = re.compile(r"\bI[-\s]?(485|765)\b", re.IGNORECASE)


def load_raw(cache_path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the ``content`` subset as a DataFrame, downloading once and caching to parquet.

    TODO [A]: datasets.load_dataset(HF_DATASET, HF_SUBSET, split="train").to_pandas();
    verify the config/split names on the HF page.
    """
    raise NotImplementedError


def filter_core(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose doc_id or title matches CORE_KEYWORDS or POLICY_MANUAL_PATTERNS.

    TODO [A]
    """
    raise NotImplementedError


def filter_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose content matches CANDIDATE_PATTERN (mentions I-485 / I-765).

    TODO [A]
    """
    raise NotImplementedError


def to_chunk_records(df: pd.DataFrame) -> list[dict]:
    """Convert cleaned rows to the shared chunk format.

    chunk_id = original dataset ``id`` (as str), doc_id = normalized URL,
    section = dataset ``section`` (empty string if missing), text = cleaned content.
    """
    records = []
    for row in df.itertuples(index=False):
        records.append(
            {
                "chunk_id": str(row.id),
                "doc_id": row.doc_id,
                "title": str(row.title or ""),
                "url": row.doc_id,
                "section": "" if pd.isna(row.section) else str(row.section),
                "text": row.content,
            }
        )
    return records


def print_stats(raw: pd.DataFrame, cleaned: pd.DataFrame, final: pd.DataFrame, seed: int) -> dict:
    """Print the required corpus statistics and return them as a dict for metadata.json.

    TODO [A]: document_type distribution, top-30 URL paths, 10 random titles
    (use ``final.sample(10, random_state=seed)``).
    """
    raise NotImplementedError


def snapshot_range(df: pd.DataFrame) -> dict:
    """Return {"created_at_min", "created_at_max", "last_updated_min", "last_updated_max"}.

    TODO [A]
    """
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the I-485/I-765 chunk corpus.")
    parser.add_argument("--scope", choices=["core", "candidate", "union"], default="core")
    parser.add_argument("--out", default=str(ROOT / "data/processed/chunks.jsonl"))
    parser.add_argument("--meta", default=str(ROOT / "data/processed/metadata.json"))
    parser.add_argument("--min-chars", type=int, default=cleaning.DEFAULT_MIN_CHARS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    set_seed(args.seed)

    raw = load_raw()
    cleaned = cleaning.clean(raw, min_chars=args.min_chars)
    core, cand = filter_core(cleaned), filter_candidates(cleaned)
    print(f"[build] core: {core['doc_id'].nunique()} pages / {len(core)} chunks")
    print(f"[build] candidate: {cand['doc_id'].nunique()} pages / {len(cand)} chunks")
    final = {
        "core": core,
        "candidate": cand,
        "union": pd.concat([core, cand]).drop_duplicates(subset="id"),
    }[args.scope]

    stats = print_stats(raw, cleaned, final, args.seed)
    records = to_chunk_records(final)
    bad = [e for r in records for e in validate_chunk(r)]
    if bad:
        raise ValueError(f"{len(bad)} invalid chunks, first: {bad[0]}")
    write_jsonl(records, args.out)

    meta = {
        "dataset": HF_DATASET,
        "subset": HF_SUBSET,
        "scope": args.scope,
        "snapshot": snapshot_range(raw),
        "stats": stats,
        "args": vars(args),
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"[build] wrote {len(records)} chunks to {args.out}")


if __name__ == "__main__":
    main()
