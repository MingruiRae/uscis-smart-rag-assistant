"""Retrieval evaluation: Recall@5, MRR and latency, overall and per q_type.  Owner: [B]

Hit rule: a retrieved chunk is relevant iff its ``url`` is in the question's
``gold_urls`` (page-level relevance). Questions with ``answerable == False``
(out_of_scope) have no gold urls and are excluded from Recall/MRR; they are
still timed and their top-1 scores are saved for threshold tuning in verify.py.

Outputs (results/):
    retrieval_<tag>_overall.csv   one row per method
    retrieval_<tag>_by_qtype.csv  one row per (method, q_type)
    retrieval_<tag>_runs.jsonl    per-question hits, ranks, latency, top-1 score
    figures/retrieval_<tag>_*.png

Usage:
    python -m src.eval.eval_retrieval --methods bm25 dense hybrid hybrid_rerank \
        --chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl --tag main
    python -m src.eval.eval_retrieval --methods dense --model BAAI/bge-base-en-v1.5 --tag bge_base
"""

from __future__ import annotations

import argparse

from src.common.io import DEFAULT_CHUNKS, DEFAULT_EVAL, RESULTS_DIR
from src.common.seed import DEFAULT_SEED

K = 5


def first_relevant_rank(retrieved_urls: list[str], gold_urls: list[str]) -> int | None:
    """1-based rank of the first retrieved url in gold_urls, or None."""
    gold = set(gold_urls)
    for rank, url in enumerate(retrieved_urls, start=1):
        if url in gold:
            return rank
    return None


def recall_at_k(retrieved_urls: list[str], gold_urls: list[str], k: int = K) -> float:
    """1.0 if any of the top-k retrieved urls is a gold url, else 0.0 (hit-rate style)."""
    rank = first_relevant_rank(retrieved_urls[:k], gold_urls)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(retrieved_urls: list[str], gold_urls: list[str], k: int | None = None) -> float:
    """1 / rank of the first relevant url (0 if none within the first ``k``, all if k is None)."""
    urls = retrieved_urls if k is None else retrieved_urls[:k]
    rank = first_relevant_rank(urls, gold_urls)
    return 0.0 if rank is None else 1.0 / rank


def evaluate_retriever(retriever, eval_items: list[dict], lookup: dict[str, dict], k: int = K) -> list[dict]:
    """Run every question; return per-question rows
    {qid, q_type, answerable, retrieved, recall, rr, latency_ms, top1_score}.

    TODO [B]: time each search with time.perf_counter (after one warm-up query).
    Use reciprocal_rank over a deeper list (e.g. k=10) or k=5 -- document the choice.
    """
    raise NotImplementedError


def aggregate(rows: list[dict]):
    """Return (overall_df, by_qtype_df): mean recall@5, MRR, mean & p95 latency, n.  TODO [B]"""
    raise NotImplementedError


def plot_results(by_qtype_df, out_prefix: str) -> None:
    """Bar charts of Recall@5 / MRR per method grouped by q_type, plus a latency chart. TODO [B]"""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrievers.")
    parser.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid", "hybrid_rerank"])
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--model", default=None, help="dense model name override")
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.parse_args()
    raise NotImplementedError("TODO [B]: build retrievers, evaluate, aggregate, save CSV + plots")


if __name__ == "__main__":
    main()
