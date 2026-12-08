"""Hybrid retrieval with Reciprocal Rank Fusion (RRF).  Owner: [B]

RRF score of a chunk d = sum over retrievers r of 1 / (rrf_k + rank_r(d)),
with rank starting at 1 and rrf_k = 60 (Cormack et al., 2009).
Each base retriever is queried for ``candidate_k`` results before fusion.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from src.retrieval.base import Hit, Retriever


def rrf_fuse(rankings: Sequence[Sequence[Hit]], rrf_k: int = 60) -> list[Hit]:
    """Fuse several ranked lists into one, sorted by RRF score (ties by chunk_id)."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (cid, _score) in enumerate(ranking, start=1):
            scores[cid] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class HybridRetriever:
    """RRF over any number of base retrievers (default use: BM25 + dense)."""

    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, candidate_k: int = 50):
        self.retrievers = list(retrievers)
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    def search(self, query: str, k: int) -> list[Hit]:
        n = max(k, self.candidate_k)
        rankings = [r.search(query, n) for r in self.retrievers]
        return rrf_fuse(rankings, self.rrf_k)[:k]
