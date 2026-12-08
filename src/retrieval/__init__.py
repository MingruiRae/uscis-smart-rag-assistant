"""Retriever factory used by eval scripts, RAG generation and the Streamlit app.

Add new methods here only, so every caller picks them up.
Heavy libraries (torch, faiss) are imported lazily inside each retriever.
"""

from __future__ import annotations

from typing import Any

from src.retrieval.base import Hit, Retriever

METHODS = ("bm25", "dense", "hybrid", "hybrid_rerank")


def build_retriever(name: str, chunks: list[dict], **kwargs: Any) -> Retriever:
    """Build a retriever by name over ``chunks``.

    kwargs: ``model_name`` (dense), ``rrf_k`` (hybrid), ``rerank_model`` / ``top_n`` (rerank).
    """
    from src.retrieval.bm25 import BM25Retriever

    if name == "bm25":
        return BM25Retriever(chunks)

    from src.retrieval.dense import DenseRetriever

    dense_kw = {k: kwargs[k] for k in ("model_name", "cache_dir") if k in kwargs}
    if name == "dense":
        return DenseRetriever(chunks, **dense_kw)

    from src.retrieval.hybrid import HybridRetriever

    hybrid = HybridRetriever(
        [BM25Retriever(chunks), DenseRetriever(chunks, **dense_kw)],
        rrf_k=kwargs.get("rrf_k", 60),
    )
    if name == "hybrid":
        return hybrid
    if name == "hybrid_rerank":
        from src.retrieval.rerank import RerankRetriever

        rr_kw = {}
        if "rerank_model" in kwargs:
            rr_kw["model_name"] = kwargs["rerank_model"]
        if "top_n" in kwargs:
            rr_kw["top_n"] = kwargs["top_n"]
        return RerankRetriever(hybrid, chunks, **rr_kw)
    raise ValueError(f"unknown retriever '{name}', choose from {METHODS}")


__all__ = ["METHODS", "Hit", "Retriever", "build_retriever"]
