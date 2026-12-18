"""Cross-encoder re-ranking on top of any retriever.  Owner: [B]

Takes the base retriever's top ``top_n`` (default 20) and re-scores each
(query, passage) pair with ``cross-encoder/ms-marco-MiniLM-L-6-v2`` on CPU.

Usage (measure the average re-ranking cost per question, for the report):
    python -m src.retrieval.rerank --base dense --top-n 20
    python -m src.retrieval.rerank --base hybrid --chunks data/processed/chunks.jsonl \
        --eval data/eval/eval_set.jsonl
"""

from __future__ import annotations

import argparse
import time

from src.common.io import DEFAULT_CHUNKS, DEFAULT_EVAL, load_chunks, read_jsonl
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

    def _load_model(self):
        """Load the cross-encoder on CPU (once)."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(self.model_name, device="cpu")
            # safetensors is memory-mapped; for ms-marco-MiniLM-L-6-v2 the tensors land at
            # addresses that are not 4-byte aligned, and on macOS (Accelerate BLAS) every
            # Linear layer then returns NaN. Copying the parameters into fresh, aligned
            # memory fixes it.
            import torch

            with torch.no_grad():
                for param in model.model.parameters():
                    param.data = param.data.clone()
            self._model = model
        return self._model

    def score(self, query: str, chunk_ids: list[str]) -> list[float]:
        """Cross-encoder relevance scores for each chunk."""
        if not chunk_ids:
            return []
        pairs = [(query, self.texts[cid]) for cid in chunk_ids]
        scores = self._load_model().predict(pairs, show_progress_bar=False)
        return [float(s) for s in scores]

    def search(self, query: str, k: int) -> list[Hit]:
        """Re-rank base top_n and return top-k (chunk_id, ce_score)."""
        candidates = [cid for cid, _ in self.base.search(query, max(k, self.top_n))]
        scores = self.score(query, candidates)
        ranked = sorted(zip(candidates, scores), key=lambda x: (-x[1], x[0]))
        return ranked[:k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Time cross-encoder re-ranking on the eval questions.")
    parser.add_argument("--base", default="dense", help="base retriever: bm25 | dense | hybrid")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    from src.retrieval import build_retriever

    chunks = load_chunks(args.chunks)
    questions = [q["question"] for q in read_jsonl(args.eval)]
    base = build_retriever(args.base, chunks)
    rr = RerankRetriever(base, chunks, top_n=args.top_n)
    rr.search(questions[0], args.k)  # warm-up: loads both models

    base_ms, rerank_ms = [], []
    for q in questions:
        t0 = time.perf_counter()
        cands = [cid for cid, _ in base.search(q, args.top_n)]
        t1 = time.perf_counter()
        rr.score(q, cands)
        t2 = time.perf_counter()
        base_ms.append((t1 - t0) * 1000)
        rerank_ms.append((t2 - t1) * 1000)
    n = len(questions)
    print(f"{n} questions, top_n={args.top_n}, base={args.base}")
    print(f"  base retrieval : {sum(base_ms) / n:8.1f} ms / question")
    print(f"  re-ranking only: {sum(rerank_ms) / n:8.1f} ms / question")


if __name__ == "__main__":
    main()
