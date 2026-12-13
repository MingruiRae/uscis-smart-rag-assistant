"""Combine a member's candidate sources into one review CSV + a review sheet.  Owner: [A]

Inputs (all optional except --external):
  * --external  CSV from ``check_qa_alignment candidates`` (external QA matched to our corpus)
  * --llm       CSV from ``make_eval_candidates --out ...`` (LLM drafts)
  * --oos       TSV of hand-written out_of_scope questions: ``question<TAB>note`` per line
                (``#`` comments and blank lines are skipped)

Output CSV has make_eval_candidates.CSV_COLUMNS + ``source`` (what ``merge_eval convert``
reads; it ignores ``source``):
  * ``source`` = ``external:<qa_id>``, ``llm`` or ``manual`` (out_of_scope rows);
  * LLM questions that are near-duplicates of an earlier row are dropped (listed in
    the review sheet);
  * LLM rows get the same notes flags as external rows (yes/no, copies 10+ chunk words,
    form/topic only in answer, document structure) plus a time-sensitive check;
  * qids are renumbered ``<name>-001 ...`` in order external, llm, out_of_scope;
  * ``keep`` is blank everywhere: the reviewer fills it in.

The review sheet (markdown, not committed) shows each row with the first
``--evidence-chars`` characters of every source chunk.

Usage:
    python -m src.data.combine_candidates --chunks data/processed/chunks.jsonl --name A \
        --external data/eval/candidates_A_external.csv --llm data/eval/candidates_A_llm.csv \
        --oos data/eval/oos_A.tsv --out data/eval/candidates_A.csv --review data/eval/review_A.md
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from src.common.io import DEFAULT_CHUNKS, ROOT, load_chunks
from src.data.check_qa_alignment import (
    _review_flags,
    content_words,
    is_time_sensitive,
    write_candidates_csv,
)

DUP_THRESHOLD = 0.75
EVIDENCE_CHARS = 400


def read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_oos(path: str | Path) -> list[tuple[str, str]]:
    """``question<TAB>note`` lines -> [(question, note)]."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        question, _, note = line.partition("\t")
        out.append((question.strip(), note.strip()))
    return out


def similarity(a: str, b: str) -> float:
    """Max of content-word Jaccard and character-level ratio (both in [0, 1])."""
    ca, cb = content_words(a), content_words(b)
    jaccard = len(ca & cb) / len(ca | cb) if ca | cb else 0.0
    return max(jaccard, SequenceMatcher(None, a.lower(), b.lower()).ratio())


def external_source(source: str) -> str:
    """``nshportun/usa-immigration-law-qa:qa-123`` -> ``external:qa-123``."""
    return "external:" + (source.split(":", 1)[1] if ":" in source else source)


def combine(
    external: list[dict],
    llm_rows: list[dict],
    oos: list[tuple[str, str]],
    chunk_text: dict[str, str],
    name: str,
    dup_threshold: float = DUP_THRESHOLD,
) -> tuple[list[dict], list[tuple[str, str, float]]]:
    """Return ``(rows, dropped)``; ``dropped`` = (llm question, matched question, similarity)."""
    rows = [dict(r, source=external_source(r.get("source", "")), keep="") for r in external]

    dropped = []
    for r in llm_rows:
        q = r["question"].strip()
        best = max(((similarity(q, o["question"]), o["question"]) for o in rows), default=(0.0, ""))
        if best[0] >= dup_threshold:
            dropped.append((q, best[1], round(best[0], 2)))
            continue
        evidence = " ".join(chunk_text.get(c, "") for c in r.get("source_chunk_id", "").split("|"))
        flags = _review_flags({"question": q}, evidence)
        if is_time_sensitive({"question": q, "answer": r.get("reference_answer", "")}):
            flags.append("time-sensitive wording")
        rows.append(dict(r, question=q, source="llm", keep="",
                         notes="llm draft" + (f"; CHECK: {', '.join(flags)}" if flags else "")))

    for q, note in oos:
        rows.append({"question": q, "q_type": "out_of_scope", "gold_urls": "", "answerable": "no",
                     "reference_answer": "", "source_chunk_id": "", "keep": "",
                     "notes": "hand-written" + (f"; {note}" if note else ""), "source": "manual"})

    for i, r in enumerate(rows, 1):
        r["qid"] = f"{name}-{i:03d}"
    return rows, dropped


def review_markdown(rows: list[dict], dropped: list, chunks_by_id: dict[str, dict],
                    evidence_chars: int = EVIDENCE_CHARS) -> str:
    md = ["# Review sheet", "",
          f"{len(rows)} rows. Evidence = first ~{evidence_chars} chars of each source chunk.", ""]
    if dropped:
        md += ["## Dropped LLM near-duplicates", ""]
        md += [f"- `{q}` ~ `{o}` (sim {s})" for q, o, s in dropped] + [""]
    for r in rows:
        md += [f"## {r['qid']} · {r['q_type']} · {r['source']}", "",
               f"**Q:** {r['question']}", "",
               f"**Reference answer:** {r.get('reference_answer') or '_(none)_'}", "",
               f"**Gold URLs:** {r.get('gold_urls') or '_(none)_'}", ""]
        if r.get("notes"):
            md += [f"**Notes:** {r['notes']}", ""]
        for cid in filter(None, r.get("source_chunk_id", "").split("|")):
            c = chunks_by_id.get(cid)
            if c is None:
                md += [f"> `{cid}` MISSING FROM CORPUS", ""]
                continue
            text = c["text"][:evidence_chars].replace("\n", " ")
            md += [f"> `{cid}` ({c['url']})", ">",
                   f"> {text}{'…' if len(c['text']) > evidence_chars else ''}", ""]
        md += ["---", ""]
    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--name", required=True, help="member name, used in qids")
    parser.add_argument("--external", required=True)
    parser.add_argument("--llm", default=None)
    parser.add_argument("--oos", default=None)
    parser.add_argument("--out", default=None, help="default data/eval/candidates_<name>.csv")
    parser.add_argument("--review", default=None, help="default data/eval/review_<name>.md")
    parser.add_argument("--dup-threshold", type=float, default=DUP_THRESHOLD)
    parser.add_argument("--evidence-chars", type=int, default=EVIDENCE_CHARS)
    args = parser.parse_args()

    out = Path(args.out or ROOT / f"data/eval/candidates_{args.name}.csv")
    review = Path(args.review or ROOT / f"data/eval/review_{args.name}.md")
    for src in filter(None, [args.external, args.llm]):
        if Path(src).resolve() == out.resolve():
            raise SystemExit(f"--out would overwrite input {src}; back it up or pick another --out")

    chunks_by_id = {c["chunk_id"]: c for c in load_chunks(args.chunks)}
    rows, dropped = combine(
        read_csv(args.external),
        read_csv(args.llm) if args.llm else [],
        read_oos(args.oos) if args.oos else [],
        {k: c["text"] for k, c in chunks_by_id.items()},
        args.name,
        args.dup_threshold,
    )
    write_candidates_csv(rows, out)
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(review_markdown(rows, dropped, chunks_by_id, args.evidence_chars),
                      encoding="utf-8")

    print(f"[combine] by source: {dict(Counter(r['source'].split(':')[0] for r in rows))}")
    print(f"[combine] by q_type: {dict(Counter(r['q_type'] for r in rows))}")
    print(f"[combine] flagged: {sum('CHECK:' in r.get('notes', '') for r in rows)}, "
          f"dropped near-duplicates: {len(dropped)}")
    print(f"[combine] wrote {len(rows)} rows to {out} and review sheet {review}")


if __name__ == "__main__":
    main()
