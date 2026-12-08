import py_compile
from pathlib import Path

import pytest

from src.eval import eval_answers, eval_retrieval
from tests.conftest import todo

G = ["https://www.uscis.gov/i-765"]


def test_recall_at_k():
    assert eval_retrieval.recall_at_k(["u1", "u2", G[0]], G, k=5) == 1.0
    assert eval_retrieval.recall_at_k(["u1"] * 5 + [G[0]], G, k=5) == 0.0
    assert eval_retrieval.recall_at_k([], G) == 0.0


def test_reciprocal_rank():
    assert eval_retrieval.reciprocal_rank([G[0]], G) == 1.0
    assert eval_retrieval.reciprocal_rank(["a", "b", G[0]], G) == pytest.approx(1 / 3)
    assert eval_retrieval.reciprocal_rank(["a", "b", G[0]], G, k=2) == 0.0
    # several chunks from the same gold page: first one counts
    assert eval_retrieval.reciprocal_rank(["a", G[0], G[0]], G) == 0.5


@todo("B", "eval_retrieval.evaluate_retriever")
def test_evaluate_retriever_on_sample(sample_eval, sample_lookup, fake_retriever_cls):
    r = fake_retriever_cls([("sample-002", 1.0), ("sample-001", 0.5)])
    rows = eval_retrieval.evaluate_retriever(r, sample_eval, sample_lookup, k=5)
    by_qid = {row["qid"]: row for row in rows}
    assert by_qid["sample-q1"]["recall"] == 1.0 and by_qid["sample-q1"]["rr"] == 1.0
    assert by_qid["sample-q4"]["rr"] == 0.5
    assert all(row["latency_ms"] >= 0 for row in rows)


@todo("C", "eval_answers.citation_accuracy")
def test_citation_accuracy(sample_lookup):
    acc = eval_answers.citation_accuracy(["sample-002", "sample-001"], sample_lookup, G)
    assert acc == 0.5
    assert eval_answers.citation_accuracy([], sample_lookup, G) is None


@todo("C", "eval_answers.faithfulness")
def test_faithfulness():
    assert eval_answers.faithfulness([{"supported": True}, {"supported": False}]) == 0.5
    assert eval_answers.faithfulness([]) is None


@todo("C", "eval_answers.abstention_rates")
def test_abstention_rates():
    rows = [
        {"q_type": "out_of_scope", "answerable": False, "abstained": True},
        {"q_type": "exact", "answerable": True, "abstained": False},
        {"q_type": "exact", "answerable": True, "abstained": True},
    ]
    rates = eval_answers.abstention_rates(rows)
    assert rates["abstain_out_of_scope"] == 1.0
    assert rates["abstain_answerable"] == 0.5


def test_streamlit_app_compiles():
    py_compile.compile(str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py"), doraise=True)
