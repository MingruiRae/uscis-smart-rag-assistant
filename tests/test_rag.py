from types import SimpleNamespace

import openai
import pytest

from src.rag import cache, generate, llm, verify
from tests.conftest import todo


class FakeClient:
    """Mimics openai.OpenAI().chat.completions.create with scripted outcomes."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        finish = "stop"
        if isinstance(out, tuple):
            out, finish = out
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out), finish_reason=finish)])


def _rate_limit_error():
    """A RateLimitError built without touching openai's internal HTTP library."""
    err = openai.RateLimitError.__new__(openai.RateLimitError)
    Exception.__init__(err, "rate limited")
    err.response = SimpleNamespace(headers={}, status_code=429)
    err.status_code = 429
    return err


@pytest.fixture
def fake_client(monkeypatch):
    holder = {}

    def install(outcomes):
        client = FakeClient(outcomes)
        holder["client"] = client
        monkeypatch.setattr(llm, "_get_client", lambda cfg: client)
        return client

    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return install


def test_cache_roundtrip():
    key = cache.make_key({"prompt": "hi", "model": "m"})
    assert cache.get(key) is None
    cache.put(key, {"prompt": "hi"}, "hello")
    assert cache.get(key) == "hello"
    assert cache.stats()["entries"] == 1
    assert cache.clear() == 1


def test_cache_key_depends_on_all_fields():
    a = cache.make_key({"prompt": "p", "model": "m1"})
    assert a == cache.make_key({"model": "m1", "prompt": "p"})
    assert a != cache.make_key({"prompt": "p", "model": "m2"})


def test_generate_uses_cache(fake_client):
    client = fake_client(["first"])
    assert llm.generate("hello") == "first"
    assert llm.generate("hello") == "first"  # served from disk cache
    assert len(client.calls) == 1


def test_generate_retries_on_rate_limit(fake_client):
    client = fake_client([_rate_limit_error(), _rate_limit_error(), "ok"])
    assert llm.generate("retry me") == "ok"
    assert len(client.calls) == 3


def test_generate_gives_up_after_max_retries(fake_client, monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    fake_client([_rate_limit_error(), _rate_limit_error()])
    with pytest.raises(openai.RateLimitError):
        llm.generate("always limited")


def test_provider_switch(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    cfg = llm._config()
    assert cfg.base_url.startswith("https://api.groq.com")
    assert cfg.model == llm.PROVIDERS["groq"]["model"]
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    assert llm._config().model == "custom-model"
    monkeypatch.setenv("LLM_PROVIDER", "unknown")
    with pytest.raises(ValueError):
        llm._config()


def test_cache_separates_providers(fake_client, monkeypatch):
    client = fake_client(["from gemini", "from groq"])
    assert llm.generate("same prompt") == "from gemini"
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert llm.generate("same prompt") == "from groq"
    assert len(client.calls) == 2


def test_tests_cannot_reach_network():
    with pytest.raises(RuntimeError, match="must not create a real LLM client"):
        llm.generate("this would cost quota")


def test_answer_with_mock_llm(sample_chunks, sample_lookup, mock_llm, fake_retriever_cls):
    retriever = fake_retriever_cls([("sample-004", 0.9), ("sample-002", 0.8)])
    mock_llm.default = "Yes, you can file Form I-765 with Form I-485 [sample-004][sample-002] [bogus-id]."
    result = generate.answer("Can I file I-765 with I-485?", retriever, sample_lookup, k=2)
    assert result["citations"] == ["sample-004", "sample-002"]
    assert result["insufficient"] is False
    assert "sample-004" in mock_llm.prompts[0]  # context ids appear in the prompt


def test_parse_insufficient():
    out = generate.parse_answer(generate.INSUFFICIENT_MARKER, {"a"})
    assert out["insufficient"] is True and out["citations"] == []


def test_should_abstain():
    assert verify.should_abstain([], 0.5)
    assert verify.should_abstain([("a", 0.2)], 0.5)
    assert not verify.should_abstain([("a", 0.7), ("b", 0.1)], 0.5)


def test_split_sentences_keeps_citations():
    s = verify.split_sentences("You may file Form I-765 [c1]. It must be signed [c2].")
    assert s == ["You may file Form I-765 [c1].", "It must be signed [c2]."]


def test_tune_threshold_separates():
    t = verify.tune_threshold([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert 0.2 < t <= 0.8


@pytest.mark.slow
def test_nli_entailment():
    scores = verify.entailment_scores(
        ["You may file Form I-765 together with Form I-485."], "Form I-765 can be filed with Form I-485."
    )
    assert scores[0] > 0.5


# ---------------------------------------------------------------- generate (C3)
def test_build_prompt_labels_context(sample_chunks):
    prompt = generate.build_prompt("What is Form I-765?", sample_chunks[:2])
    assert "[sample-001]" in prompt and "[sample-002]" in prompt
    assert generate.INSUFFICIENT_MARKER in prompt
    assert "legal advice" in prompt
    assert prompt.rstrip().endswith("Answer:")


def test_parse_answer_citation_variants():
    allowed = {"a1", "b2", "c3"}
    out = generate.parse_answer("Yes [a1, b2]. Also this [c3][zz-9]. Footnote [see above].", allowed)
    assert out["citations"] == ["a1", "b2", "c3"]
    assert "[zz-9]" not in out["answer"]          # hallucinated id removed from text
    assert "[a1][b2]" in out["answer"]            # merged group normalized
    assert "[see above]" in out["answer"]         # non-citation brackets kept
    assert out["insufficient"] is False


def test_parse_answer_empty_is_insufficient():
    assert generate.parse_answer("", {"a"})["insufficient"] is True


# ------------------------------------------------------------------ verify (C4)
def test_is_dev_is_deterministic_and_about_30_percent():
    qids = [f"X-{i:03d}" for i in range(1000)]
    share = sum(verify.is_dev(q) for q in qids) / len(qids)
    assert 0.25 < share < 0.35
    assert [verify.is_dev(q) for q in qids] == [verify.is_dev(q) for q in qids]


def test_should_abstain_none_threshold():
    assert not verify.should_abstain([("a", -5.0)], None)


def test_split_sentences_edge_cases():
    text = "The U.S. government issues EADs [a]. You can file online. [b]\n- First item [c]\n- Second item"
    assert verify.split_sentences(text) == [
        "The U.S. government issues EADs [a].",
        "You can file online. [b]",
        "First item [c]",
        "Second item",
    ]
    assert verify.split_sentences("") == []
    assert verify.strip_citations("Yes you can [a][b].") == "Yes you can."


def test_tune_threshold_single_class_never_abstains():
    t = verify.tune_threshold([0.5, 0.7], [True, True])
    assert t < 0.5


def _fake_nli(premises, hypothesis):
    # "entailed" iff the hypothesis' first word appears in some premise
    word = hypothesis.split()[0].lower()
    return [1.0 if word in p.lower() else 0.0 for p in premises]


def _result(answer, hits, insufficient=False):
    allowed = {cid for cid, _ in hits}
    parsed = generate.parse_answer(answer, allowed)
    parsed["insufficient"] = parsed["insufficient"] or insufficient
    return {**parsed, "question": "q", "retrieved": hits, "raw": answer}


def test_verify_filters_unsupported_sentences(sample_lookup):
    hits = [("sample-004", 0.9), ("sample-002", 0.8)]
    res = _result("Employment authorization may be requested [sample-002]. Bananas are yellow [sample-004].", hits)
    out = verify.verify_answer(res, sample_lookup, threshold=0.5, nli_fn=_fake_nli)
    assert out["abstained"] is False
    assert [s["supported"] for s in out["sentences"]] == [True, False]
    assert out["verified_answer"] == "Employment authorization may be requested [sample-002]."
    assert out["verified_citations"] == ["sample-002"]


def test_verify_abstain_reasons(sample_lookup):
    hits = [("sample-004", 0.3)]
    low = verify.verify_answer(_result("Employment is fine [sample-004].", hits), sample_lookup, 0.5, nli_fn=_fake_nli)
    assert low["abstained"] and low["abstain_reason"] == "low_score"
    assert low["verified_answer"] == verify.ABSTAIN_MESSAGE
    none = verify.verify_answer(_result("Bananas [sample-004].", hits), sample_lookup, 0.1, nli_fn=_fake_nli)
    assert none["abstain_reason"] == "no_supported_sentences"
    refused = verify.verify_answer(_result(generate.INSUFFICIENT_MARKER, hits), sample_lookup, 0.1, nli_fn=_fake_nli)
    assert refused["abstain_reason"] == "model_insufficient"


def test_verify_uncited_sentence_checked_against_all_retrieved(sample_lookup):
    hits = [("sample-001", 0.9), ("sample-002", 0.8)]
    out = verify.verify_answer(_result("Employment authorization exists.", hits), sample_lookup, None, nli_fn=_fake_nli)
    assert out["sentences"][0]["supported"] is True


def test_thresholds_file_merges(tmp_path):
    path = tmp_path / "t.json"
    verify.save_thresholds({"bm25": 1.0}, path)
    verify.save_thresholds({"dense": 0.5}, path)
    assert verify.load_thresholds(path) == {"bm25": 1.0, "dense": 0.5}


def test_dev_scores_from_runs():
    rows = [{"qid": q, "answerable": True, "top1_score": 1.0, "method": "bm25"} for q in ("X-001", "X-002", "X-003", "X-004")]
    grouped = verify.dev_top1_scores_from_runs(rows)
    n_dev = sum(verify.is_dev(r["qid"]) for r in rows)
    assert sum(len(s) for s, _ in grouped.values()) == n_dev


def test_premise_windows():
    w = verify.premise_windows("A one. B two. C three.")
    assert w == ["A one.", "B two.", "C three.", "A one. B two.", "B two. C three."]
    assert verify.premise_windows("Single sentence") == ["Single sentence"]


def test_groq_sends_reasoning_extras(fake_client, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    client = fake_client(["answer"])
    assert llm.generate("q") == "answer"
    assert client.calls[0]["extra_body"]["reasoning_effort"] == "low"
    monkeypatch.setenv("LLM_MODEL", "some-other-model")  # extras only apply to the preset model
    client = fake_client(["answer2"])
    llm.generate("q")
    assert "extra_body" not in client.calls[0]


def test_gemini_sends_low_reasoning(fake_client):
    client = fake_client(["answer"])
    llm.generate("q")
    assert client.calls[0]["extra_body"] == {"reasoning_effort": "low"}


def test_truncated_reply_not_cached(fake_client):
    client = fake_client([("[{\"q_type\": \"ex", "length"), "full"])
    assert llm.generate("q").startswith("[{")
    assert llm.generate("q") == "full"  # second call hits the API again, not the cache
    assert len(client.calls) == 2
    assert llm.generate("q") == "full"  # now cached
    assert len(client.calls) == 2
