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
CITATION_RE = re.compile(r"\[([^\[\]\s]+)\]")
DISCLAIMER = "This is general information, not legal advice."


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Build the grounded-QA prompt (context blocks labeled [chunk_id], citation + refusal rules).

    TODO [C]
    """
    raise NotImplementedError


def parse_answer(raw: str, allowed_ids: set[str]) -> dict:
    """Extract answer text, cited chunk_ids (only those in ``allowed_ids``, in order,
    de-duplicated) and the insufficient flag from the raw model output.

    TODO [C]: use CITATION_RE; decide how to handle citations to unknown ids.
    """
    raise NotImplementedError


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
