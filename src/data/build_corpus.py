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
    python -m src.data.build_corpus --report          # stats for all scopes, writes nothing
    python -m src.data.build_corpus --scope core --out data/processed/chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from urllib.parse import urlsplit

import pandas as pd

from src.common.io import ROOT, write_jsonl
from src.common.schema import validate_chunk
from src.common.seed import DEFAULT_SEED, set_seed
from src.data import clean as cleaning

HF_DATASET = "0xrphl/USCIS-knowledge-base-full-website"
HF_SUBSET = "content"
RAW_PATH = ROOT / "data/raw/content.parquet"
CLEAN_PATH = ROOT / "data/raw/clean.parquet"

CORE_KEYWORDS: tuple[str, ...] = (
    "i-485",
    "i-765",
    "adjustment-of-status",
    "employment-authorization",
    "green-card",
)
# Regexes matched against doc_id. Chosen from the URL-path counts of the cleaned data:
#   Volume 7  = "Adjustment of Status" (parts A-F, ~81 pages)
#   Volume 10 = "Employment Authorization" (parts A-B, ~8 pages)
# The trailing (?:-|$) keeps volume-1 from matching volume-10/11/12.
POLICY_MANUAL_PATTERNS: tuple[str, ...] = (
    r"/policy-manual/volume-7(?:-|$)",
    r"/policy-manual/volume-10(?:-|$)",
)
# Regexes on doc_id removed from the core set after filter_core. The blank forms/worksheets
# are mostly field labels and checkboxes with little prose, so they add retrieval noise; the
# instruction PDFs (*instr.pdf, e.g. i-485instr.pdf, i-765instr.pdf, i-765vinstr.pdf) are kept.
# Exact filenames only, anchored with $: "/i-485.pdf" does not match "/i-485instr.pdf".
EXCLUDE_DOC_PATTERNS: tuple[str, ...] = (
    r"/i-485\.pdf$",
    r"/i-765\.pdf$",
    r"/i-485supa\.pdf$",
    r"/i-485supj\.pdf$",
    r"/i-765v\.pdf$",
    r"/i-765ws\.pdf$",
)
# Spanish pages (www.uscis.gov/es/...) are excluded from every set.
SPANISH_URL_RE = re.compile(r"^https?://[^/]+/es(?:/|$)")

CANDIDATE_PATTERN = re.compile(r"\bI[-\s]?(?:485|765)\b", re.IGNORECASE)


def load_raw(cache_path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the ``content`` subset as a DataFrame, downloading once and caching to parquet."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return pd.read_parquet(cache_path)
    from datasets import load_dataset  # heavy import, only needed for the first download

    df = load_dataset(HF_DATASET, HF_SUBSET, split="train").to_pandas()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[build] downloaded {len(df)} rows to {cache_path}")
    return df


def load_cleaned(raw: pd.DataFrame, min_chars: int, cache_path: Path = CLEAN_PATH,
                 rebuild: bool = False) -> pd.DataFrame:
    """Read the cached output of clean.clean(), or run it on ``raw`` and cache the result.

    The cache does not record ``min_chars``; pass ``rebuild=True`` after changing it
    or the cleaning rules.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        print(f"[build] using cached cleaned data {cache_path}")
        return pd.read_parquet(cache_path)
    cleaned = cleaning.clean(raw, min_chars=min_chars)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(cache_path, index=False)
    return cleaned


def _not_spanish(df: pd.DataFrame) -> pd.Series:
    return ~df["doc_id"].str.contains(SPANISH_URL_RE)


def filter_core(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose doc_id or title matches CORE_KEYWORDS or POLICY_MANUAL_PATTERNS.

    Keywords are substring matches on the lowercased doc_id / title; Policy Manual
    patterns are regexes on doc_id. Spanish (/es/) pages are excluded.
    """
    url = df["doc_id"].fillna("").str.lower()
    title = df["title"].fillna("").astype(str).str.lower()
    kw = "|".join(re.escape(k) for k in CORE_KEYWORDS)
    mask = url.str.contains(kw) | title.str.contains(kw)
    if POLICY_MANUAL_PATTERNS:
        mask |= url.str.contains("|".join(f"(?:{p})" for p in POLICY_MANUAL_PATTERNS))
    return df[mask & _not_spanish(df)]


def exclude_docs(df: pd.DataFrame, patterns: tuple[str, ...] = EXCLUDE_DOC_PATTERNS) -> pd.DataFrame:
    """Drop rows whose doc_id matches any of ``patterns`` (applied after filter_core)."""
    if not patterns:
        return df
    mask = df["doc_id"].fillna("").str.contains("|".join(f"(?:{p})" for p in patterns))
    return df[~mask]


def filter_candidates(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose content matches CANDIDATE_PATTERN (mentions I-485 / I-765).

    Spanish (/es/) pages are excluded.
    """
    mask = df["content"].fillna("").str.contains(CANDIDATE_PATTERN)
    return df[mask & _not_spanish(df)]


def url_path_prefix(url: str, levels: int = 2) -> str:
    """First ``levels`` path segments of a URL, e.g. '/policy-manual/volume-7-part-a'."""
    segs = [s for s in urlsplit(url).path.split("/") if s]
    return "/" + "/".join(segs[:levels])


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
    """Print the required corpus statistics and return them as a dict for metadata.json."""
    doc_types = final["document_type"].fillna("<missing>").value_counts()
    paths = final["doc_id"].map(url_path_prefix).value_counts().head(30)
    titles = final.sample(min(10, len(final)), random_state=seed)["title"].astype(str).tolist()
    stats = {
        "raw_rows": len(raw),
        "clean_rows": len(cleaned),
        "pages": int(final["doc_id"].nunique()),
        "chunks": len(final),
        "document_type": {str(k): int(v) for k, v in doc_types.items()},
        "top_url_paths": {str(k): int(v) for k, v in paths.items()},
        "random_titles": titles,
    }
    print(f"[stats] raw rows: {stats['raw_rows']}  after cleaning: {stats['clean_rows']}")
    print(f"[stats] selected: {stats['pages']} pages / {stats['chunks']} chunks")
    print("[stats] document_type:")
    for k, v in stats["document_type"].items():
        print(f"    {v:6d}  {k}")
    print("[stats] top-30 URL paths (first two levels):")
    for k, v in stats["top_url_paths"].items():
        print(f"    {v:6d}  {k}")
    print("[stats] 10 random titles:")
    for t in titles:
        print(f"    - {t}")
    return stats


def snapshot_range(df: pd.DataFrame) -> dict:
    """Return {"created_at_min", "created_at_max", "last_updated_min", "last_updated_max"}.

    Values are ISO-8601 UTC strings (None if a column is missing or nothing parses).
    """
    out = {}
    for col in ("created_at", "last_updated"):
        ts = cleaning._parse_dates(df[col]) if col in df else pd.Series(dtype="datetime64[ns, UTC]")
        lo, hi = ts.min(), ts.max()
        out[f"{col}_min"] = None if pd.isna(lo) else lo.isoformat()
        out[f"{col}_max"] = None if pd.isna(hi) else hi.isoformat()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the I-485/I-765 chunk corpus.")
    parser.add_argument("--scope", choices=["core", "candidate", "union"], default="core")
    parser.add_argument("--out", default=str(ROOT / "data/processed/chunks.jsonl"))
    parser.add_argument("--meta", default=str(ROOT / "data/processed/metadata.json"))
    parser.add_argument("--min-chars", type=int, default=cleaning.DEFAULT_MIN_CHARS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--rebuild-clean", action="store_true",
                        help=f"re-run clean() even if {CLEAN_PATH.name} exists")
    parser.add_argument("--report", action="store_true",
                        help="print stats for core, candidate and union, then exit without writing")
    args = parser.parse_args()
    set_seed(args.seed)

    raw = load_raw()
    cleaned = load_cleaned(raw, args.min_chars, rebuild=args.rebuild_clean)
    core, cand = exclude_docs(filter_core(cleaned)), filter_candidates(cleaned)
    print(f"[build] core: {core['doc_id'].nunique()} pages / {len(core)} chunks")
    print(f"[build] candidate: {cand['doc_id'].nunique()} pages / {len(cand)} chunks")
    sets = {
        "core": core,
        "candidate": cand,
        "union": pd.concat([core, cand]).drop_duplicates(subset="id"),
    }
    if args.report:
        for name, df in sets.items():
            print(f"\n========== {name} ==========")
            print_stats(raw, cleaned, df, args.seed)
        print("\n[build] snapshot:", snapshot_range(raw))
        return
    final = sets[args.scope]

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
        "exclude_doc_patterns": list(EXCLUDE_DOC_PATTERNS) if args.scope in ("core", "union") else [],
        "snapshot": snapshot_range(raw),
        "stats": stats,
        "args": vars(args),
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"[build] wrote {len(records)} chunks to {args.out}")


if __name__ == "__main__":
    main()
