"""BM25 keyword baseline (rank-bm25).  Owner: [B] (moved from [A])

Usage (quick manual check):
    python -m src.retrieval.bm25 --chunks data/sample/chunks.jsonl --query "work permit" --k 5
"""

from __future__ import annotations

import argparse
import re

from src.common.io import DEFAULT_CHUNKS, load_chunks
from src.retrieval.base import Hit

# Form numbers in any spelling: "I-485", "I485", "i 485", "I–765" -> "i-485" / "i-765".
# Only single-letter USCIS prefixes are joined across a space, so "a 10 day" is untouched.
FORM_RE = re.compile(r"\b([ing])\s*[-\u2010-\u2015]?\s*(\d{2,4})\b")
# A token is a form number ("i-485") or a plain alphanumeric word; other hyphenated
# words are split ("adjustment-of-status" -> adjustment, status) so they match queries.
TOKEN_RE = re.compile(r"[a-z]-\d{2,4}\b|[a-z0-9]+")

# Small built-in English stopword list (no extra dependency). Kept short on purpose:
# words like "not", "no", "before", "after" can matter for eligibility questions.
STOPWORDS = frozenset(
    """
    a an the and or but if then else of to in on at by for with from as into onto about
    is are was were be been being am do does did doing have has had having
    i me my mine we our ours you your yours he him his she her hers it its they them their theirs
    this that these those there here what which who whom whose when where why how
    can could should would will shall may might must
    so than too very just also only own same such both each few more most other some any all
    up down out over under again further once s t
    """.split()
)


def normalize_forms(text: str) -> str:
    """Lowercase and rewrite form numbers to the canonical ``i-485`` shape."""
    return FORM_RE.sub(lambda m: f"{m.group(1)}-{m.group(2)}", text.lower())


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that keeps form numbers like ``i-485`` as one token.

    Steps: lowercase -> unify form numbers (I485 / i 485 / I-485 -> i-485) ->
    split into tokens -> drop English stopwords. No stemming (keeps exact legal
    terms such as "parolee" vs "parole" distinct).
    """
    return [t for t in TOKEN_RE.findall(normalize_forms(text)) if t not in STOPWORDS]


def chunk_to_document(chunk: dict) -> str:
    """Text indexed for a chunk: title + section + text (same fields as dense.py)."""
    parts = [chunk.get("title", ""), chunk.get("section", ""), chunk.get("text", "")]
    return "\n".join(p for p in parts if p)


class BM25Retriever:
    """BM25Okapi over title + section + text of each chunk."""

    name = "bm25"

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.k1, self.b = k1, b
        corpus = [tokenize(chunk_to_document(c)) for c in chunks]
        # rank_bm25 divides by the average document length, so guard an all-empty corpus.
        self._bm25 = BM25Okapi([doc or ["<empty>"] for doc in corpus], k1=k1, b=b) if chunks else None

    def search(self, query: str, k: int) -> list[Hit]:
        """Return top-k (chunk_id, bm25_score), highest first (ties broken by corpus order)."""
        if self._bm25 is None or k <= 0:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.chunk_ids[i], float(scores[i])) for i in order]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a BM25 query.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    for cid, score in BM25Retriever(load_chunks(args.chunks)).search(args.query, args.k):
        print(f"{score:8.3f}  {cid}")


if __name__ == "__main__":
    main()
