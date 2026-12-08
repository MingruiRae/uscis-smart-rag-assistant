"""Cross-encoder re-ranking on top of any retriever.  Owner: [B]

Takes the base retriever's top ``top_n`` (default 20) and re-scores each
(query, passage) pair with ``cross-encoder/ms-marco-MiniLM-L-6-v2`` on CPU.
"""

from __future__ import annotations

from src.retrieval.base import Hit, Retriever

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankRetriever:
    """Wraps ``base`` and re-orders its top_n hits by cross-encoder score."""

    def __init__(
        self,
        base: Retriever,
        chunks: list[dict],
        model_name: str = DEFAULT_RERANK_MODEL,
        top_n: int = 20,
    ):
        self.base = base
        self.name = f"{base.name}_rerank"
        self.texts = {c["chunk_id"]: c["text"] for c in chunks}
        self.model_name = model_name
        self.top_n = top_n
        self._model = None  # sentence_transformers.CrossEncoder, loaded lazily

    def score(self, query: str, chunk_ids: list[str]) -> list[float]:
        """Cross-encoder relevance scores for each chunk. TODO [B]"""
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[Hit]:
        """Re-rank base top_n and return top-k (chunk_id, ce_score). TODO [B]"""
        raise NotImplementedError
