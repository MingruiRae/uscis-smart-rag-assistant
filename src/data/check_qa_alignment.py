"""Check whether ``nshportun/usa-immigration-law-qa`` can be used as our eval set.  Owner: [A]

Questions to answer (print a short report and save results/qa_alignment.json):
  * how many Q&A items mention I-485 / I-765 / adjustment of status / work permit
  * whether those items carry source URLs, and how many normalize to a doc_id in
    our chunks.jsonl
  * 10 example matched / unmatched items

If coverage is poor, the team falls back to LLM-drafted questions
(make_eval_candidates.py) + human review.

Usage:
    python -m src.data.check_qa_alignment --chunks data/processed/chunks.jsonl
"""

from __future__ import annotations

import argparse
import json
import re

from src.common.io import DEFAULT_CHUNKS, RESULTS_DIR, load_chunks

QA_DATASET = "nshportun/usa-immigration-law-qa"
RELEVANT_PATTERN = re.compile(
    r"\bI[-\s]?(485|765)\b|adjust(ment)? of status|employment authorization|work permit|\bEAD\b",
    re.IGNORECASE,
)


def is_relevant(text: str) -> bool:
    """True if a Q&A item's text concerns I-485 / I-765 topics."""
    return bool(RELEVANT_PATTERN.search(text or ""))


def load_qa() -> list[dict]:
    """Download the Q&A dataset and return rows as dicts.

    TODO [A]: inspect column names on HF first (question / answer / source url?).
    """
    raise NotImplementedError


def alignment_report(qa_rows: list[dict], our_doc_ids: set[str]) -> dict:
    """Return counts {total, relevant, with_url, url_matched} plus example rows.

    TODO [A]: normalize each source URL with normalize_url before matching.
    """
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Q&A dataset alignment with our corpus.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--out", default=str(RESULTS_DIR / "qa_alignment.json"))
    args = parser.parse_args()
    doc_ids = {c["doc_id"] for c in load_chunks(args.chunks)}
    report = alignment_report(load_qa(), doc_ids)
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
