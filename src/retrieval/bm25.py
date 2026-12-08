"""BM25 keyword baseline (rank-bm25).  Owner: [A]

Usage (quick manual check):
    python -m src.retrieval.bm25 --chunks data/sample/chunks.jsonl --query "work permit" --k 5
"""

from __future__ import annotations

import argparse
import re

from src.common.io import DEFAULT_CHUNKS, load_chunks
from src.retrieval.base import Hit

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that keeps form numbers like ``i-485`` as one token.

    TODO [A]: decide on stopword removal / stemming; also map "i485" -> "i-485".
    """
    raise NotImplementedError


class BM25Retriever:
    """BM25Okapi over title + section + text of each chunk."""

    name = "bm25"

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.k1, self.b = k1, b
        # TODO [A]: tokenize documents and build rank_bm25.BM25Okapi(corpus, k1=k1, b=b)
        self._bm25 = None

    def search(self, query: str, k: int) -> list[Hit]:
        """Return top-k (chunk_id, bm25_score), highest first. TODO [A]"""
        raise NotImplementedError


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
