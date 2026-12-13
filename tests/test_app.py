"""Streamlit demo (A8): fake backend shape, per-stage fallback, display helpers, UI smoke test."""

from pathlib import Path

import pytest

from app import backend
from src.rag import verify

ROOT = Path(__file__).resolve().parents[1]
GENERATE_KEYS = {"question", "answer", "citations", "insufficient", "retrieved", "raw"}
VERIFY_KEYS = {"abstained", "abstain_reason", "sentences", "verified_answer", "verified_citations"}
SENTENCE_KEYS = {"text", "citations", "entail", "supported"}
IN_SCOPE = "What is Form I-765 used for?"
OUT_OF_SCOPE = "How do I renew my U.S. passport?"


@pytest.fixture
def scorer(sample_chunks):
    return backend.KeywordRetriever(sample_chunks)


def _fake(question, sample_chunks, sample_lookup, scorer, k=5):
    return backend.run_pipeline(question, "hybrid", k, False, sample_chunks, sample_lookup, scorer)


def test_keyword_retriever_follows_contract(scorer, sample_chunks):
    hits = scorer.search("Form I-765 employment authorization document", 3)
    ids = {c["chunk_id"] for c in sample_chunks}
    assert 0 < len(hits) <= 3 and all(isinstance(c, str) and c in ids for c, _ in hits)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)
    assert hits[0][0] == "sample-002"
    assert backend.terms("file i485 and I 765") == ["file", "i-485", "i-765"]


def test_fake_result_has_generate_and_verify_shape(sample_chunks, sample_lookup, scorer):
    run = _fake(IN_SCOPE, sample_chunks, sample_lookup, scorer)
    r = run.result
    assert set(r) == GENERATE_KEYS | VERIFY_KEYS
    assert run.stages == {"retrieve": "fake", "generate": "fake", "verify": "fake"} and not run.notices
    assert r["abstained"] is False and r["abstain_reason"] is None
    retrieved = [cid for cid, _ in r["retrieved"]]
    assert r["citations"] and set(r["citations"]) <= set(retrieved)
    assert set(r["verified_citations"]) <= set(r["citations"])
    assert all(f"[{cid}]" in r["answer"] for cid in r["citations"])
    assert r["sentences"] and all(set(s) == SENTENCE_KEYS for s in r["sentences"])
    assert isinstance(r["retrieved"][0], tuple) and isinstance(r["retrieved"][0][1], float)


@pytest.mark.parametrize("question", [OUT_OF_SCOPE, "Should I hire a lawyer to appeal my denied asylum case?"])
def test_fake_abstains_out_of_scope(question, sample_chunks, sample_lookup, scorer):
    r = _fake(question, sample_chunks, sample_lookup, scorer).result
    assert r["abstained"] is True
    assert r["abstain_reason"] in {"model_insufficient", "low_score", "no_supported_sentences"}
    assert r["verified_answer"] == verify.ABSTAIN_MESSAGE and r["verified_citations"] == []


def test_fake_generate_output_is_accepted_by_real_verify(sample_chunks, sample_lookup, scorer):
    """C's real verify_answer (with an injected NLI) must accept the fake generate result
    and add exactly the keys our fake verify adds."""
    hits = scorer.search(IN_SCOPE, 5)
    gen = backend.fake_generate(IN_SCOPE, hits, sample_lookup, scorer)
    assert set(gen) == GENERATE_KEYS
    real = verify.verify_answer(gen, sample_lookup, threshold=None, nli_fn=lambda premises, h: [0.9])
    fake = backend.fake_verify(gen, sample_lookup, scorer, threshold=None)
    assert set(real) == set(fake) == GENERATE_KEYS | VERIFY_KEYS
    assert real["abstained"] is fake["abstained"] is False


class _Retriever:
    name = "stub"

    def search(self, query, k):
        return [("sample-002", 9.0), ("sample-001", 1.0)][:k]


def _raise(exc):
    def fn(*_args, **_kwargs):
        raise exc
    return fn


def test_fallback_when_retriever_not_implemented(sample_chunks, sample_lookup, scorer):
    run = backend.run_pipeline(
        IN_SCOPE, "bm25", 5, True, sample_chunks, sample_lookup, scorer,
        build_retriever=_raise(NotImplementedError("BM25Retriever.search")),
        generate_fn=_raise(RuntimeError("No API key for provider 'gemini'. Set LLM_API_KEY")),
        verify_fn=_raise(NotImplementedError()),
    )
    assert run.stages == {"retrieve": "fake", "generate": "fake", "verify": "fake"}
    assert len(run.notices) == 3
    assert "not implemented" in run.notices[0] and "bm25" in run.notices[0]
    assert "no LLM API key" in run.notices[1]
    assert set(run.result) == GENERATE_KEYS | VERIFY_KEYS and run.result["abstained"] is False


def test_real_stages_used_when_available(sample_chunks, sample_lookup, scorer):
    calls = {}

    def gen(question, retriever, lookup, k):
        calls["hits"] = retriever.search(question, k)
        return {"question": question, "answer": "Use it to request an EAD [sample-002].",
                "citations": ["sample-002"], "insufficient": False, "retrieved": calls["hits"], "raw": "x"}

    def ver(result, lookup, threshold):
        calls["threshold"] = threshold
        return verify.verify_answer(result, lookup, threshold, nli_fn=lambda p, h: [0.9])

    run = backend.run_pipeline(
        IN_SCOPE, "hybrid", 2, True, sample_chunks, sample_lookup, scorer,
        thresholds={"hybrid": 0.5}, build_retriever=lambda name, chunks: _Retriever(),
        generate_fn=gen, verify_fn=ver,
    )
    assert run.stages == {"retrieve": "real", "generate": "real", "verify": "real"} and not run.notices
    assert calls == {"hits": [("sample-002", 9.0), ("sample-001", 1.0)], "threshold": 0.5}
    assert run.result["verified_citations"] == ["sample-002"]


def test_real_generate_failure_keeps_real_retrieval(sample_chunks, sample_lookup, scorer):
    run = backend.run_pipeline(
        IN_SCOPE, "dense", 2, True, sample_chunks, sample_lookup, scorer,
        build_retriever=lambda name, chunks: _Retriever(),
        generate_fn=_raise(RuntimeError("No API key for provider 'groq'.")),
        verify_fn=_raise(NotImplementedError()),
    )
    assert run.stages == {"retrieve": "real", "generate": "fake", "verify": "fake"}
    assert run.result["retrieved"] == [("sample-002", 9.0), ("sample-001", 1.0)]


def test_display_helpers(sample_lookup):
    result = {"verified_answer": "A [sample-002]. B [sample-001][sample-002]. See [7 USCIS-PM B.8].",
              "verified_citations": ["sample-002", "sample-001"]}
    assert backend.display_answer(result) == "A [1]. B [2] [1]. See [7 USCIS-PM B.8]."
    cards = backend.source_cards(result, sample_lookup)
    assert [(c["n"], c["chunk_id"]) for c in cards] == [(1, "sample-002"), (2, "sample-001")]
    assert cards[0]["url"] == sample_lookup["sample-002"]["url"] and cards[0]["title"]
    assert len(backend.excerpt("word " * 200, 50)) <= 52


def test_streamlit_ui_fake_mode(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr("sys.argv", ["streamlit_app.py", "--chunks", str(ROOT / "data/sample/chunks.jsonl")])
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.sidebar.selectbox[0].options == ["bm25", "dense", "hybrid", "hybrid_rerank"]

    at.text_input[0].input(IN_SCOPE).run()
    assert not at.exception
    assert at.success and "[1]" in at.success[0].value
    assert any("sample-002" in c.value for c in at.caption)

    at.text_input[0].input(OUT_OF_SCOPE).run()
    assert not at.exception and not at.success
    assert any(verify.ABSTAIN_MESSAGE in w.value for w in at.warning)
