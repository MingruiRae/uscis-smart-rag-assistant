"""Convert reviewed CSVs and merge per-member eval parts.  Owner: [A]

Subcommands:
  convert  reviewed candidates CSV (keep == y) -> data/eval/eval_part_<name>.jsonl
  merge    data/eval/eval_part_*.jsonl -> data/eval/eval_set.jsonl (validated)

Usage:
    python -m src.data.merge_eval convert --csv data/eval/candidates_A.csv --name A
    python -m src.data.merge_eval merge --chunks data/processed/chunks.jsonl
"""

from __future__ import annotations

import argparse
import csv
import glob
from collections import Counter
from pathlib import Path

from src.common.io import DEFAULT_CHUNKS, ROOT, load_chunks, read_jsonl, write_jsonl
from src.common.schema import Q_TYPES, validate_eval_item
from src.common.urls import normalize_url

EVAL_DIR = ROOT / "data/eval"


def _parse_bool(value: str) -> bool:
    return str(value).strip().lower() in {"true", "1", "y", "yes"}


def csv_to_items(csv_path: str | Path) -> list[dict]:
    """Read a reviewed candidates CSV and return eval items for rows with keep == y."""
    items = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if str(row.get("keep", "")).strip().lower() not in {"y", "yes"}:
                continue
            urls = [normalize_url(u) for u in row["gold_urls"].split("|") if u.strip()]
            items.append(
                {
                    "qid": row["qid"].strip(),
                    "question": row["question"].strip(),
                    "q_type": row["q_type"].strip(),
                    "gold_urls": urls,
                    "answerable": _parse_bool(row["answerable"]),
                    "reference_answer": row.get("reference_answer", "").strip(),
                }
            )
    return items


def validate_items(items: list[dict], known_doc_ids: set[str] | None = None) -> list[str]:
    """Schema checks + duplicate qids + gold urls must exist in the corpus (if given)."""
    errors: list[str] = []
    for item in items:
        errors.extend(validate_eval_item(item))
    dup = [q for q, n in Counter(i.get("qid") for i in items).items() if n > 1]
    if dup:
        errors.append(f"duplicate qids: {dup}")
    if known_doc_ids is not None:
        for item in items:
            missing = [u for u in item.get("gold_urls", []) if u not in known_doc_ids]
            if missing:
                errors.append(f"eval {item.get('qid')}: gold urls not in corpus: {missing}")
    return errors


def merge_parts(part_paths: list[str | Path], known_doc_ids: set[str] | None = None) -> list[dict]:
    """Concatenate parts (sorted by path), validate, and return the merged list.

    Raises ValueError listing every problem if validation fails.
    """
    items: list[dict] = []
    for p in sorted(map(str, part_paths)):
        items.extend(read_jsonl(p))
    errors = validate_items(items, known_doc_ids)
    if errors:
        raise ValueError("eval set invalid:\n  " + "\n  ".join(errors))
    return items


def summarize(items: list[dict]) -> dict[str, int]:
    """Count questions per q_type (all Q_TYPES present, zero if missing)."""
    counts = Counter(i["q_type"] for i in items)
    return {t: counts.get(t, 0) for t in Q_TYPES}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--csv", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--out", default=None)
    m = sub.add_parser("merge")
    m.add_argument("--parts", default=str(EVAL_DIR / "eval_part_*.jsonl"), help="glob pattern")
    m.add_argument("--chunks", default=str(DEFAULT_CHUNKS), help="corpus for gold-url check")
    m.add_argument("--no-corpus-check", action="store_true")
    m.add_argument("--out", default=str(EVAL_DIR / "eval_set.jsonl"))
    args = parser.parse_args()

    if args.cmd == "convert":
        items = csv_to_items(args.csv)
        errors = validate_items(items)
        if errors:
            raise SystemExit("invalid rows:\n  " + "\n  ".join(errors))
        out = args.out or EVAL_DIR / f"eval_part_{args.name}.jsonl"
        write_jsonl(items, out)
        print(f"[merge_eval] {len(items)} items -> {out}  {summarize(items)}")
    else:
        parts = glob.glob(args.parts)
        if not parts:
            raise SystemExit(f"no files match {args.parts}")
        doc_ids = None if args.no_corpus_check else {c["doc_id"] for c in load_chunks(args.chunks)}
        items = merge_parts(parts, doc_ids)
        write_jsonl(items, args.out)
        print(f"[merge_eval] merged {len(parts)} parts, {len(items)} items -> {args.out}")
        print(f"[merge_eval] per q_type: {summarize(items)}")


if __name__ == "__main__":
    main()
