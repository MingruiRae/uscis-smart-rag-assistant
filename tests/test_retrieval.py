import pytest

from src.retrieval import build_retriever
from src.retrieval.base import Retriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.hybrid import HybridRetriever, rrf_fuse
from tests.conftest import todo


def test_rrf_fuse_math():
    a = [("x", 9.0), ("y", 5.0)]
    b = [("y", 0.9), ("z", 0.8)]
    fused = dict(rrf_fuse([a, b], rrf_k=60))
    assert fused["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["x"] == pytest.approx(1 / 61)
    assert fused["z"] == pytest.approx(1 / 62)
    assert [cid for cid, _ in rrf_fuse([a, b])][0] == "y"


def test_hybrid_retriever_with_fakes(fake_retriever_cls):
    r1 = fake_retriever_cls([("a", 3.0), ("b", 2.0), ("c", 1.0)])
    r2 = fake_retriever_cls([("c", 0.9), ("a", 0.5)])
    hybrid = HybridRetriever([r1, r2], rrf_k=60)
    hits = hybrid.search("q", 2)
    assert [cid for cid, _ in hits] == ["a", "c"]
    assert isinstance(hybrid, Retriever)


def test_factory_rejects_unknown(sample_chunks):
    with pytest.raises(ValueError):
        build_retriever("nope", sample_chunks)


def _check_contract(hits, k, chunk_ids):
    assert len(hits) <= k
    assert all(isinstance(cid, str) and cid in chunk_ids for cid, _ in hits)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


@todo("A", "bm25.tokenize / BM25Retriever")
def test_bm25_on_sample(sample_chunks):
    r = BM25Retriever(sample_chunks)
    hits = r.search("Form I-765 employment authorization document", 3)
    _check_contract(hits, 3, {c["chunk_id"] for c in sample_chunks})
    assert hits[0][0] == "sample-002"


@todo("A", "bm25.tokenize")
def test_tokenize_keeps_form_numbers():
    from src.retrieval.bm25 import tokenize

    assert "i-485" in tokenize("File Form I-485 now")
    assert "i-485" in tokenize("file i485")


@pytest.mark.slow
@todo("B", "DenseRetriever")
def test_dense_on_sample(sample_chunks, tmp_path):
    from src.retrieval.dense import DenseRetriever

    r = DenseRetriever(sample_chunks, cache_dir=tmp_path)
    r.build()
    hits = r.search("Can I get a work permit?", 3)
    _check_contract(hits, 3, {c["chunk_id"] for c in sample_chunks})
    assert (tmp_path / "BAAI__bge-small-en-v1.5").exists()  # cache written


@pytest.mark.slow
@todo("B", "RerankRetriever")
def test_rerank_on_sample(sample_chunks, fake_retriever_cls):
    from src.retrieval.rerank import RerankRetriever

    base = fake_retriever_cls([(c["chunk_id"], 1.0) for c in sample_chunks])
    hits = RerankRetriever(base, sample_chunks, top_n=5).search("What is Form I-765 used for?", 3)
    _check_contract(hits, 3, {c["chunk_id"] for c in sample_chunks})
    assert hits[0][0] == "sample-002"
