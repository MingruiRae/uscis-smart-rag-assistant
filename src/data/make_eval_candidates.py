"""Draft evaluation questions from chunks with the LLM, for human review.  Owner: [C]

For each sampled chunk the LLM drafts questions of the requested q_types:
  * exact       -- uses the form number / page wording ("What is Form I-765 used for?")
  * paraphrase  -- same need WITHOUT the form number or page wording
                   ("How do I get permission to work while my green card case is pending?")
  * cross_form  -- needs information about both I-485 and I-765
Out-of-scope questions are written by hand (legal advice, other forms, fees, news).
Avoid time-sensitive facts (fees, processing times, dates): the snapshot is from mid-2025.

Output CSV columns (one row per draft question):
    qid, question, q_type, gold_urls, answerable, reference_answer, source_chunk_id, keep, notes
Reviewers set ``keep`` to y/n and edit cells, then run
``python -m src.data.merge_eval convert`` to produce data/eval/eval_part_<name>.jsonl.

Usage:
    python -m src.data.make_eval_candidates --chunks data/processed/chunks.jsonl \
        --n 15 --name A --out data/eval/candidates_A.csv --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from src.common.io import DEFAULT_CHUNKS, ROOT, load_chunks
from src.common.seed import DEFAULT_SEED, set_seed
from src.rag import llm  # always call llm.generate(...) so tests can mock it

CSV_COLUMNS = [
    "qid",
    "question",
    "q_type",
    "gold_urls",
    "answerable",
    "reference_answer",
    "source_chunk_id",
    "keep",
    "notes",
]
DRAFT_Q_TYPES = ("exact", "paraphrase", "cross_form")


def sample_chunks(chunks: list[dict], n: int, seed: int, offset: int = 0) -> list[dict]:
    """Deterministically sample ``n`` chunks.

    ``offset`` lets the three members draw disjoint samples from the same seeded
    permutation (e.g. A: offset 0, B: offset n, C: offset 2n).
    TODO [C]: optionally stratify by doc_id so one long page does not dominate.
    """
    rng = random.Random(seed)
    order = list(range(len(chunks)))
    rng.shuffle(order)
    return [chunks[i] for i in order[offset : offset + n]]


def build_prompt(chunk: dict, q_types: tuple[str, ...] = DRAFT_Q_TYPES) -> str:
    """Prompt asking for one question per q_type + a short reference answer, as JSON.

    TODO [C]
    """
    raise NotImplementedError


def parse_response(raw: str, chunk: dict) -> list[dict]:
    """Parse the LLM JSON output into CSV rows (gold_urls = [chunk["url"]], answerable=True).

    Must tolerate code fences / trailing text around the JSON.
    TODO [C]
    """
    raise NotImplementedError


def draft_questions(chunks: list[dict], name: str) -> list[dict]:
    """Call the LLM once per chunk and return CSV rows with qids ``<name>-<nnn>``."""
    rows: list[dict] = []
    for chunk in chunks:
        raw = llm.generate(build_prompt(chunk))
        rows.extend(parse_response(raw, chunk))
    for i, row in enumerate(rows, 1):
        row["qid"] = f"{name}-{i:03d}"
        row.setdefault("keep", "")
        row.setdefault("notes", "")
    return rows


def write_csv(rows: list[dict], path: str | Path) -> None:
    """Write rows to CSV; gold_urls is joined with ``|``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if isinstance(out.get("gold_urls"), list):
                out["gold_urls"] = "|".join(out["gold_urls"])
            writer.writerow({k: out.get(k, "") for k in CSV_COLUMNS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft eval questions with the LLM.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--n", type=int, default=15, help="number of chunks to sample")
    parser.add_argument("--offset", type=int, default=0, help="start position in seeded order")
    parser.add_argument("--name", required=True, help="reviewer name, used in qids")
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    set_seed(args.seed)
    out = args.out or ROOT / f"data/eval/candidates_{args.name}.csv"
    sampled = sample_chunks(load_chunks(args.chunks), args.n, args.seed, args.offset)
    rows = draft_questions(sampled, args.name)
    write_csv(rows, out)
    print(f"[candidates] wrote {len(rows)} draft questions to {out}")


if __name__ == "__main__":
    main()
