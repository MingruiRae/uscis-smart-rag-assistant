"""Grounded answer generation with chunk_id citations.  Owner: [C]

Contract with verify.py / eval_answers.py / the app:
  * The prompt contains the top-k chunks (default 5), each labeled with its chunk_id.
  * The model must answer ONLY from that context, cite every claim inline as
    ``[chunk_id]``, and reply with the exact marker INSUFFICIENT_MARKER when the
    context does not contain the answer.
  * The system gives general information only, never legal advice.

``answer()`` returns:
    {"question", "answer", "citations": [chunk_id, ...], "insufficient": bool,
     "retrieved": [(chunk_id, score), ...], "raw": <model text>}

Usage:
    python -m src.rag.generate --retriever bm25 --question "What is Form I-765?"
"""

from __future__ import annotations

import argparse
import json
import re

from src.common.io import DEFAULT_CHUNKS, chunk_lookup, load_chunks
from src.rag import llm  # call llm.generate(...) via the module so tests can mock it
from src.retrieval.base import Retriever

TOP_K = 5
INSUFFICIENT_MARKER = "INSUFFICIENT_EVIDENCE"
# A bracket group, e.g. "[abc-1]" or "[abc-1, abc-2]" (models sometimes merge citations).
CITATION_RE = re.compile(r"\[([^\[\]\n]+)\]")
_SPLIT_RE = re.compile(r"[,;]\s*|\s+")
DISCLAIMER = "This is general information, not legal advice."


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Build the grounded-QA prompt (context blocks labeled [chunk_id], citation + refusal rules)."""
    blocks = []
    for c in chunks:
        header = f"[{c['chunk_id']}] {c.get('title', '')}"
        if c.get("section"):
            header += f" — {c['section']}"
        blocks.append(f"{header}\nURL: {c.get('url', '')}\n{c['text']}")
    context = "\n\n---\n\n".join(blocks)
    return f"""You answer questions about USCIS forms I-485 and I-765 using ONLY the context \
passages below, taken from uscis.gov. Each passage starts with its ID in square brackets.

Rules:
1. Use only facts stated in the context. Do not use outside knowledge.
2. After every sentence, cite the passage(s) that support it with their ID in square \
brackets, e.g. "You may file both forms together [{chunks[0]['chunk_id'] if chunks else 'id'}]." \
Use only IDs that appear in the context.
3. If the context does not contain enough information to answer, reply with exactly \
{INSUFFICIENT_MARKER} and nothing else.
4. Give general information only. Do not give legal advice or tell the user what they \
personally should do.
5. Be concise: at most 5 sentences, plain text, no headings.

Context:
{context}

Question: {question}

Answer:"""


def _ids_in_group(group: str, allowed_ids: set[str]) -> list[str]:
    """IDs from one bracket group that are allowed (handles "a, b" and "a; b")."""
    group = group.strip()
    if group in allowed_ids:
        return [group]
    return [p for p in _SPLIT_RE.split(group) if p in allowed_ids]


def extract_citations(text: str, allowed_ids: set[str]) -> list[str]:
    """Allowed chunk_ids cited in ``text``, in order of first appearance, de-duplicated."""
    seen: list[str] = []
    for m in CITATION_RE.finditer(text):
        for cid in _ids_in_group(m.group(1), allowed_ids):
            if cid not in seen:
                seen.append(cid)
    return seen


def clean_citations(text: str, allowed_ids: set[str]) -> str:
    """Rewrite citation groups to canonical ``[id]`` form; drop groups that look like
    citations (no spaces) but name no allowed id, i.e. hallucinated ids."""

    def repl(m: re.Match) -> str:
        ids = _ids_in_group(m.group(1), allowed_ids)
        if ids:
            return "".join(f"[{cid}]" for cid in ids)
        return "" if " " not in m.group(1).strip() else m.group(0)

    text = CITATION_RE.sub(repl, text)
    return re.sub(r"[ \t]+([.,;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()


def parse_answer(raw: str, allowed_ids: set[str]) -> dict:
    """Extract answer text, cited chunk_ids (only those in ``allowed_ids``, in order,
    de-duplicated) and the insufficient flag from the raw model output.

    Citations to ids outside the context are treated as hallucinated: they are not
    counted and are removed from the answer text.
    """
    raw = raw or ""
    insufficient = INSUFFICIENT_MARKER in raw
    text = raw.replace(INSUFFICIENT_MARKER, "").strip()
    citations = extract_citations(text, allowed_ids)
    return {
        "answer": clean_citations(text, allowed_ids),
        "citations": citations,
        "insufficient": insufficient or not text,
    }


def answer(question: str, retriever: Retriever, lookup: dict[str, dict], k: int = TOP_K) -> dict:
    """Retrieve top-k chunks, call the LLM, and parse the cited answer."""
    hits = retriever.search(question, k)
    context = [lookup[cid] for cid, _ in hits]
    raw = llm.generate(build_prompt(question, context))
    result = parse_answer(raw, {c["chunk_id"] for c in context})
    result.update({"question": question, "retrieved": hits, "raw": raw})
    return result


def main() -> None:
    from src.retrieval import METHODS, build_retriever

    parser = argparse.ArgumentParser(description="Answer one question with RAG.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--retriever", choices=METHODS, default="hybrid")
    parser.add_argument("--question", required=True)
    parser.add_argument("--k", type=int, default=TOP_K)
    args = parser.parse_args()
    chunks = load_chunks(args.chunks)
    result = answer(args.question, build_retriever(args.retriever, chunks), chunk_lookup(chunks), args.k)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
