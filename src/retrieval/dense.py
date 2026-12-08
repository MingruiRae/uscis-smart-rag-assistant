"""Dense retrieval: sentence-transformers embeddings + FAISS.  Owner: [B]

* ``model_name`` is a parameter (default BAAI/bge-small-en-v1.5; compare with
  BAAI/bge-base-en-v1.5).
* Embeddings are L2-normalized and searched with ``faiss.IndexFlatIP`` (cosine).
* BGE models expect the query prefix
  "Represent this sentence for searching relevant passages: " (documents get none).
* Embeddings and the index are cached under ``cache_dir/<model_slug>/`` together
  with a fingerprint of the chunk ids, so re-runs skip encoding and a changed
  corpus triggers a rebuild.

Usage:
    python -m src.retrieval.dense --chunks data/processed/chunks.jsonl --build
    python -m src.retrieval.dense --query "can I work while my green card is pending" --k 5
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from src.common.io import DEFAULT_CHUNKS, ROOT, load_chunks
from src.retrieval.base import Hit

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CACHE_DIR = ROOT / "data/processed/index"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def model_slug(model_name: str) -> str:
    """Filesystem-safe name for a HF model id."""
    return model_name.replace("/", "__")


def corpus_fingerprint(chunk_ids: list[str]) -> str:
    """Stable hash of the ordered chunk ids (detects a changed corpus)."""
    return hashlib.sha1("\n".join(chunk_ids).encode("utf-8")).hexdigest()[:16]


def chunk_to_passage(chunk: dict) -> str:
    """Text that gets embedded for a chunk (title + section + text)."""
    parts = [chunk.get("title", ""), chunk.get("section", ""), chunk["text"]]
    return "\n".join(p for p in parts if p)


class DenseRetriever:
    """Bi-encoder retriever with an on-disk embedding/index cache."""

    name = "dense"

    def __init__(
        self,
        chunks: list[dict],
        model_name: str = DEFAULT_MODEL,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        batch_size: int = 64,
    ):
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) / model_slug(model_name)
        self.batch_size = batch_size
        self._chunks = chunks
        self._model = None  # SentenceTransformer, loaded lazily
        self._index = None  # faiss index, loaded/built lazily

    def build(self) -> None:
        """Encode all chunks (or load from cache) and build the FAISS index.

        TODO [B]: load model on CPU, encode with normalize_embeddings=True,
        save embeddings.npy / index.faiss / meta.json (fingerprint, model, dim).
        """
        raise NotImplementedError

    def encode_query(self, query: str):
        """Return a normalized query embedding (adds BGE prefix for bge models). TODO [B]"""
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[Hit]:
        """Return top-k (chunk_id, cosine_similarity), highest first. TODO [B]"""
        raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Build / query the dense index.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--build", action="store_true", help="only build the cache")
    parser.add_argument("--query", default=None)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    r = DenseRetriever(load_chunks(args.chunks), model_name=args.model, cache_dir=args.cache_dir)
    r.build()
    if args.query:
        for cid, score in r.search(args.query, args.k):
            print(f"{score:8.4f}  {cid}")


if __name__ == "__main__":
    main()
