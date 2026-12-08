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
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=out))])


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


@todo("C", "generate.build_prompt / parse_answer")
def test_answer_with_mock_llm(sample_chunks, sample_lookup, mock_llm, fake_retriever_cls):
    retriever = fake_retriever_cls([("sample-004", 0.9), ("sample-002", 0.8)])
    mock_llm.default = "Yes, you can file Form I-765 with Form I-485 [sample-004][sample-002] [bogus-id]."
    result = generate.answer("Can I file I-765 with I-485?", retriever, sample_lookup, k=2)
    assert result["citations"] == ["sample-004", "sample-002"]
    assert result["insufficient"] is False
    assert "sample-004" in mock_llm.prompts[0]  # context ids appear in the prompt


@todo("C", "generate.parse_answer")
def test_parse_insufficient():
    out = generate.parse_answer(generate.INSUFFICIENT_MARKER, {"a"})
    assert out["insufficient"] is True and out["citations"] == []


@todo("C", "verify.should_abstain")
def test_should_abstain():
    assert verify.should_abstain([], 0.5)
    assert verify.should_abstain([("a", 0.2)], 0.5)
    assert not verify.should_abstain([("a", 0.7), ("b", 0.1)], 0.5)


@todo("C", "verify.split_sentences")
def test_split_sentences_keeps_citations():
    s = verify.split_sentences("You may file Form I-765 [c1]. It must be signed [c2].")
    assert s == ["You may file Form I-765 [c1].", "It must be signed [c2]."]


@todo("C", "verify.tune_threshold")
def test_tune_threshold_separates():
    t = verify.tune_threshold([0.9, 0.8, 0.2, 0.1], [True, True, False, False])
    assert 0.2 < t <= 0.8


@pytest.mark.slow
@todo("C", "verify.entailment_scores")
def test_nli_entailment():
    scores = verify.entailment_scores(
        ["You may file Form I-765 together with Form I-485."], "Form I-765 can be filed with Form I-485."
    )
    assert scores[0] > 0.5
