"""Retriever interface shared by every retrieval method.

Contract (do not change without notifying the team):
    search(query: str, k: int) -> list[tuple[str, float]]
returns up to ``k`` (chunk_id, score) pairs sorted by descending relevance.
Scores are only comparable within one retriever (BM25, cosine and RRF scales differ).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

Hit = tuple[str, float]


@runtime_checkable
class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]:
        """Return top-k (chunk_id, score) pairs, highest score first."""
        ...
