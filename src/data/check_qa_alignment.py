"""Check whether ``nshportun/usa-immigration-law-qa`` can be used as our eval set.  Owner: [A]

Questions to answer (print a short report and save results/qa_alignment.json):
  * how many Q&A items mention I-485 / I-765 / adjustment of status / work permit
  * whether those items carry source URLs, and how many normalize to a doc_id in
    our chunks.jsonl
  * 10 example matched / unmatched items

If coverage is poor, the team falls back to LLM-drafted questions
(make_eval_candidates.py) + human review.

Dataset notes (inspected 2026-12): splits train (16,065) + test (993); one
``source_url`` string per row, never empty. About half the rows share a placeholder
URL pointing at another HF dataset, and a few hundred hold local PDF paths
(``v1/data_raw/...``). Neither names a web page, so neither counts as a usable URL.

Usage:
    python -m src.data.check_qa_alignment --chunks data/processed/chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.common.io import DEFAULT_CHUNKS, RESULTS_DIR, load_chunks
from src.common.urls import normalize_url

QA_DATASET = "nshportun/usa-immigration-law-qa"
RELEVANT_PATTERN = re.compile(
    r"\bI[-\s]?(485|765)\b|adjust(ment)? of status|employment authorization|work permit|\bEAD\b",
    re.IGNORECASE,
)
# Hosts whose URLs are dataset placeholders rather than source pages.
PLACEHOLDER_HOSTS = {"huggingface.co"}
N_EXAMPLES = 10
SAMPLE_TEXT_CHARS = 300


def is_relevant(text: str) -> bool:
    """True if a Q&A item's text concerns I-485 / I-765 topics."""
    return bool(RELEVANT_PATTERN.search(text or ""))


def page_url(raw: str) -> str:
    """Normalized URL if ``raw`` names a real web page, else ``""``.

    Local file paths (no scheme) and placeholder hosts are rejected.
    """
    raw = (raw or "").strip()
    if not raw.lower().startswith(("http://", "https://")):
        return ""
    url = normalize_url(raw)
    host = urlsplit(url).netloc
    if not host or host in PLACEHOLDER_HOSTS:
        return ""
    return url


def _load_hf():
    from datasets import load_dataset  # heavy import, only needed when running the CLI

    return load_dataset(QA_DATASET)


def load_qa(dataset: Any = None) -> list[dict]:
    """Return every Q&A row (all splits) as a dict.

    Each row keeps the dataset's own fields and adds ``url`` (alias of
    ``source_url``, the key :func:`alignment_report` reads) and ``split``.
    Pass an already loaded ``DatasetDict`` to avoid a second load.
    """
    dataset = dataset if dataset is not None else _load_hf()
    rows = []
    for split, ds in dataset.items():
        for r in ds:
            rows.append(dict(r, url=r.get("source_url") or "", split=split))
    return rows


def inspect_dataset(dataset: Any, n_samples: int = 3) -> None:
    """Print splits, row counts, field types and a few truncated sample rows."""
    print(f"== {QA_DATASET} ==")
    for split, ds in dataset.items():
        print(f"split {split}: {len(ds):,} rows")
    first = next(iter(dataset.values()))
    print("fields:")
    for name, feat in first.features.items():
        print(f"  {name}: {feat}")
    print(f"{n_samples} sample rows:")
    for i in range(min(n_samples, len(first))):
        row = {k: (v if len(str(v)) <= SAMPLE_TEXT_CHARS else str(v)[:SAMPLE_TEXT_CHARS] + "...")
               for k, v in first[i].items()}
        print(json.dumps(row, ensure_ascii=False, indent=2, default=str))

    urls = [r for ds in dataset.values() for r in ds["source_url"]]
    hosts = Counter(urlsplit((u or "").strip()).netloc or "<no host>" for u in urls)
    print("source_url hosts:", hosts.most_common(8))
    print(f"source_url: {sum(not (u or '').strip() for u in urls)} empty, "
          f"{sum(bool(page_url(u)) for u in urls):,} usable page URLs, "
          f"{len(set(urls)):,} distinct values")


def alignment_report(qa_rows: list[dict], our_doc_ids: set[str]) -> dict:
    """Return counts {total, relevant, with_url, url_matched} plus example rows.

    * relevant: :func:`is_relevant` on question + answer.
    * with_url: relevant items whose ``url`` is a real page (see :func:`page_url`).
    * url_matched: relevant items whose normalized URL is a doc_id in our corpus.
    * match_rate: url_matched / relevant.
    * url_matched_any: items of any topic whose URL is in our corpus (their source
      page is in scope even when the text does not name a form).
    """
    relevant = with_url = matched = matched_any = 0
    matched_pages: set[str] = set()
    unmatched_urls: Counter[str] = Counter()
    ex_matched: list[dict] = []
    ex_unmatched: list[dict] = []

    for r in qa_rows:
        url = page_url(r.get("url") or r.get("source_url") or "")
        in_corpus = bool(url) and url in our_doc_ids
        matched_any += in_corpus
        if not is_relevant(f"{r.get('question', '')} {r.get('answer', '')}"):
            continue
        relevant += 1
        with_url += bool(url)
        example = {"qa_id": r.get("qa_id"), "question": r.get("question"),
                   "raw_url": r.get("url") or r.get("source_url"), "url": url}
        if in_corpus:
            matched += 1
            matched_pages.add(url)
            if len(ex_matched) < N_EXAMPLES:
                ex_matched.append(example)
        else:
            if url:
                unmatched_urls[url] += 1
            if len(ex_unmatched) < N_EXAMPLES:
                ex_unmatched.append(example)

    return {
        "total": len(qa_rows),
        "relevant": relevant,
        "with_url": with_url,
        "url_matched": matched,
        "match_rate": round(matched / relevant, 4) if relevant else 0.0,
        "url_matched_pages": len(matched_pages),
        "url_matched_any": matched_any,
        "corpus_pages": len(our_doc_ids),
        "top_unmatched_urls": unmatched_urls.most_common(N_EXAMPLES),
        "examples": {"matched": ex_matched, "unmatched": ex_unmatched},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Q&A dataset alignment with our corpus.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS),
                        help="corpus chunks.jsonl (default: sample data)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "qa_alignment.json"))
    args = parser.parse_args()

    doc_ids = {c["doc_id"] for c in load_chunks(args.chunks)}
    dataset = _load_hf()
    inspect_dataset(dataset)

    report = alignment_report(load_qa(dataset), doc_ids)
    print(f"\n== alignment vs {args.chunks} ({len(doc_ids):,} pages) ==")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    for kind in ("matched", "unmatched"):
        print(f"example {kind}:")
        for ex in report["examples"][kind][:5]:
            print(f"  {ex['url'] or ex['raw_url']}  | {ex['question'][:100]}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
