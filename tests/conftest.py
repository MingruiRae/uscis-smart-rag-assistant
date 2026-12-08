"""Shared fixtures. No test may call a real LLM API or touch the real cache."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common.io import chunk_lookup, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CHUNKS = ROOT / "data/sample/chunks.jsonl"
SAMPLE_EVAL = ROOT / "data/sample/eval_set.jsonl"


def todo(owner: str, what: str):
    """Mark a test as expected to fail until the stub is implemented.

    Only NotImplementedError counts as the expected failure; any other error is
    reported as a real failure. Remove the marker once the code is written.
    """
    return pytest.mark.xfail(raises=NotImplementedError, reason=f"TODO [{owner}]: {what}", strict=False)


@pytest.fixture(autouse=True)
def _isolate_llm(tmp_path, monkeypatch):
    """Use a temp cache dir and make any accidental real API call fail loudly."""
    monkeypatch.setenv("LLM_CACHE_DIR", str(tmp_path / "llm_cache"))
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-real")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MIN_INTERVAL", "0")

    def _no_network(cfg):
        raise RuntimeError("Tests must not create a real LLM client; use the mock_llm fixture.")

    monkeypatch.setattr("src.rag.llm._get_client", _no_network)


@pytest.fixture
def sample_chunks() -> list[dict]:
    return read_jsonl(SAMPLE_CHUNKS)


@pytest.fixture
def sample_lookup(sample_chunks) -> dict[str, dict]:
    return chunk_lookup(sample_chunks)


@pytest.fixture
def sample_eval() -> list[dict]:
    return read_jsonl(SAMPLE_EVAL)


@pytest.fixture
def mock_llm(monkeypatch):
    """Replace llm.generate with a canned responder and record prompts.

    Usage: ``mock_llm.responses.append("text")`` to queue replies; otherwise
    ``mock_llm.default`` is returned. ``mock_llm.prompts`` lists received prompts.
    """

    class _Mock:
        def __init__(self):
            self.prompts: list[str] = []
            self.responses: list[str] = []
            self.default = "Mock answer [sample-001]."

        def __call__(self, prompt: str, **kwargs) -> str:
            self.prompts.append(prompt)
            return self.responses.pop(0) if self.responses else self.default

    mock = _Mock()
    monkeypatch.setattr("src.rag.llm.generate", mock)
    return mock


class FakeRetriever:
    """Deterministic retriever returning a fixed ranking (for testing downstream code)."""

    def __init__(self, ranking: list[tuple[str, float]], name: str = "fake"):
        self.ranking = ranking
        self.name = name

    def search(self, query: str, k: int):
        return self.ranking[:k]


@pytest.fixture
def fake_retriever_cls():
    return FakeRetriever
