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
import json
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

    # ------------------------------------------------------------------ helpers
    @property
    def _meta_path(self) -> Path:
        return self.cache_dir / "meta.json"

    @property
    def _index_path(self) -> Path:
        return self.cache_dir / "index.faiss"

    @property
    def _emb_path(self) -> Path:
        return self.cache_dir / "embeddings.npy"

    def _load_model(self):
        """Load the sentence-transformers model on CPU (once)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _cache_is_valid(self, fingerprint: str) -> bool:
        if not (self._meta_path.exists() and self._index_path.exists()):
            return False
        try:
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return meta.get("fingerprint") == fingerprint and meta.get("model") == self.model_name

    # --------------------------------------------------------------- public API
    def build(self) -> None:
        """Encode all chunks (or load from cache) and build the FAISS index.

        Cache layout under ``cache_dir/<model_slug>/``: ``embeddings.npy``,
        ``index.faiss`` and ``meta.json`` (fingerprint, model, dim, n). The cache
        is reused only when the fingerprint of the chunk ids and the model match.
        """
        import faiss
        import numpy as np

        if self._index is not None:
            return
        fingerprint = corpus_fingerprint(self.chunk_ids)
        if self._cache_is_valid(fingerprint):
            self._index = faiss.read_index(str(self._index_path))
            print(f"[dense] loaded cached index ({self._index.ntotal} vectors) from {self.cache_dir}")
            return

        print(f"[dense] encoding {len(self._chunks)} chunks with {self.model_name} (CPU) ...")
        model = self._load_model()
        passages = [chunk_to_passage(c) for c in self._chunks]
        emb = model.encode(
            passages,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(passages) > self.batch_size,
            convert_to_numpy=True,
        )
        emb = np.asarray(emb, dtype="float32")
        dim = int(emb.shape[1])
        index = faiss.IndexFlatIP(dim)  # inner product on unit vectors == cosine
        index.add(emb)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(self._emb_path, emb)
        faiss.write_index(index, str(self._index_path))
        meta = {"fingerprint": fingerprint, "model": self.model_name, "dim": dim, "n": len(self.chunk_ids)}
        self._meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self._index = index
        print(f"[dense] saved index ({index.ntotal} x {dim}) to {self.cache_dir}")

    def encode_query(self, query: str):
        """Return a normalized query embedding (adds BGE prefix for bge models)."""
        import numpy as np

        text = BGE_QUERY_PREFIX + query if "bge" in self.model_name.lower() else query
        vec = self._load_model().encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vec, dtype="float32")[0]

    def search(self, query: str, k: int) -> list[Hit]:
        """Return top-k (chunk_id, cosine_similarity), highest first."""
        if self._index is None:
            self.build()
        k = min(k, len(self.chunk_ids))
        if k <= 0:
            return []
        q = self.encode_query(query)
        scores, idx = self._index.search(q[None, :], k)
        return [(self.chunk_ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]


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
