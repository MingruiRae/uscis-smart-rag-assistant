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
import json
import random
import re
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

# LLMs often emit typographic characters (e.g. "I\u2011485" with a non-breaking hyphen).
# BM25 tokenizes those differently from the corpus' "I-485", so map them to ASCII.
_ASCII_MAP = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u00a0": " ", "\u202f": " ",
})


def normalize_text(text: str) -> str:
    """Replace typographic hyphens, quotes and non-breaking spaces with ASCII."""
    return text.translate(_ASCII_MAP)


def sample_chunks(chunks: list[dict], n: int, seed: int, offset: int = 0) -> list[dict]:
    """Deterministically sample ``n`` chunks.

    ``offset`` lets the three members draw disjoint samples from the same seeded
    permutation (e.g. A: offset 0, B: offset n, C: offset 2n).

    Stratified by page: the seeded order lists one chunk from every page before
    a second chunk from any page, so a long page cannot dominate the sample.
    """
    rng = random.Random(seed)
    order = list(range(len(chunks)))
    rng.shuffle(order)
    seen: dict[str, int] = {}
    depth = []
    for i in order:
        doc = chunks[i]["doc_id"]
        depth.append(seen.get(doc, 0))
        seen[doc] = seen.get(doc, 0) + 1
    # stable sort keeps the shuffled order within each depth level
    order = [i for _, i in sorted(zip(depth, order), key=lambda x: x[0])]
    return [chunks[i] for i in order[offset : offset + n]]


Q_TYPE_RULES = {
    "exact": (
        "uses the form number (e.g. 'Form I-485') or the page's own wording; "
        "a reader could find the answer by keyword search"
    ),
    "paraphrase": (
        "asks for the same kind of information the way an applicant would, WITHOUT any "
        "form number and WITHOUT copying phrases from the passage "
        "(e.g. 'Can I work while my green card case is pending?')"
    ),
    "cross_form": (
        "needs information about BOTH the green card / adjustment application (I-485) and "
        "the work permit / employment authorization application (I-765); only write one if "
        "the passage itself covers both"
    ),
}


def build_prompt(chunk: dict, q_types: tuple[str, ...] = DRAFT_Q_TYPES) -> str:
    """Prompt asking for one question per q_type + a short reference answer, as JSON."""
    rules = "\n".join(f'- "{t}": {Q_TYPE_RULES[t]}' for t in q_types)
    return f"""You are helping build an evaluation set for a question-answering system about \
USCIS forms I-485 and I-765. Write test questions that are answered by the passage below.

Passage title: {chunk.get("title", "")}
Passage URL: {chunk.get("url", "")}
Passage:
\"\"\"
{chunk["text"]}
\"\"\"

Write at most one question for each of these types:
{rules}

Rules:
- The passage alone must fully answer the question.
- Do NOT ask about fees, dollar amounts, processing times, deadlines, dates, or anything \
that changes over time.
- Do NOT ask yes/no questions whose answer is stated in the question itself.
- Do NOT copy a sentence from the passage into the question.
- Skip a type if the passage does not support a good question of that type.
- "reference_answer": 1-2 sentences, based only on the passage.

Return ONLY a JSON array, no other text, in this format:
[{{"q_type": "exact", "question": "...", "reference_answer": "..."}}]"""


_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


def parse_response(raw: str, chunk: dict) -> list[dict]:
    """Parse the LLM JSON output into CSV rows (gold_urls = [chunk["url"]], answerable=True).

    Tolerates code fences / text around the JSON. Items with an unknown q_type or
    an empty question are dropped. Returns [] (with a warning) if nothing parses.
    """
    match = _JSON_ARRAY_RE.search(raw or "")
    try:
        items = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        items = None
    if not isinstance(items, list):
        print(f"[candidates] WARNING: could not parse LLM output for chunk {chunk['chunk_id']}")
        return []
    rows = []
    for item in items:
        if not isinstance(item, dict):
            continue
        q_type = str(item.get("q_type", "")).strip()
        question = normalize_text(str(item.get("question", ""))).strip()
        if q_type not in DRAFT_Q_TYPES or not question:
            continue
        rows.append(
            {
                "question": question,
                "q_type": q_type,
                "gold_urls": [chunk["url"]],
                "answerable": True,
                "reference_answer": normalize_text(str(item.get("reference_answer", ""))).strip(),
                "source_chunk_id": chunk["chunk_id"],
            }
        )
    return rows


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
