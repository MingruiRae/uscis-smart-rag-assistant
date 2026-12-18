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


def test_evaluate_retriever_on_sample(sample_eval, sample_lookup, fake_retriever_cls):
    r = fake_retriever_cls([("sample-002", 1.0), ("sample-001", 0.5)])
    rows = eval_retrieval.evaluate_retriever(r, sample_eval, sample_lookup, k=5)
    by_qid = {row["qid"]: row for row in rows}
    assert by_qid["sample-q1"]["recall"] == 1.0 and by_qid["sample-q1"]["rr"] == 1.0
    assert by_qid["sample-q4"]["rr"] == 0.5
    assert all(row["latency_ms"] >= 0 for row in rows)


def test_citation_accuracy(sample_lookup):
    acc = eval_answers.citation_accuracy(["sample-002", "sample-001"], sample_lookup, G)
    assert acc == 0.5
    assert eval_answers.citation_accuracy([], sample_lookup, G) is None


def test_faithfulness():
    assert eval_answers.faithfulness([{"supported": True}, {"supported": False}]) == 0.5
    assert eval_answers.faithfulness([]) is None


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


def test_parse_judge():
    assert eval_answers.parse_judge('{"score": 5, "reason": "ok"}') == 1.0
    assert eval_answers.parse_judge('```json\n{"score": 1}\n```') == 0.0
    assert eval_answers.parse_judge("no idea") is None


def _word_nli(premises, hypothesis):
    word = hypothesis.split()[0].lower()
    return [1.0 if word in p.lower() else 0.0 for p in premises]


def test_evaluate_item_both_conditions(sample_eval, sample_lookup, mock_llm, fake_retriever_cls):
    item = next(i for i in sample_eval if i["qid"] == "sample-q1")  # gold: /i-765
    retriever = fake_retriever_cls([("sample-002", 0.9), ("sample-001", 0.4)])
    mock_llm.responses = [
        "Employment authorization is requested with Form I-765 [sample-002]. Bananas grow on trees [sample-001].",
        '{"score": 4}', '{"score": 5}',  # judge: no_verify, then verify
    ]
    rows = eval_answers.evaluate_item(item, retriever, sample_lookup, threshold=0.5, k=2,
                                      use_judge=True, nli_fn=_word_nli)
    by = {r["condition"]: r for r in rows}
    assert by["no_verify"]["faithfulness_nli"] == 0.5
    assert by["no_verify"]["citation_accuracy"] == 0.5
    assert by["verify"]["citations"] == ["sample-002"]
    assert by["verify"]["citation_accuracy"] == 1.0
    assert by["no_verify"]["faithfulness_judge"] == 0.75 and by["verify"]["faithfulness_judge"] == 1.0
    assert len(mock_llm.prompts) == 3


def test_evaluate_item_low_score_abstains_only_with_verify(sample_eval, sample_lookup, mock_llm, fake_retriever_cls):
    item = next(i for i in sample_eval if i["q_type"] == "out_of_scope")
    retriever = fake_retriever_cls([("sample-001", 0.1)])
    mock_llm.default = "Use Form I-485 [sample-001]."
    rows = eval_answers.evaluate_item(item, retriever, sample_lookup, threshold=0.5, k=1,
                                      use_judge=False, nli_fn=_word_nli)
    by = {r["condition"]: r for r in rows}
    assert by["no_verify"]["abstained"] is False
    assert by["verify"]["abstained"] is True and by["verify"]["abstain_reason"] == "low_score"
    metrics = {(m["condition"], m["q_type"]): m for m in eval_answers.aggregate(rows)}
    assert metrics[("verify", "ALL")]["abstain_out_of_scope"] == 1.0
    assert metrics[("no_verify", "ALL")]["abstain_out_of_scope"] == 0.0


def test_select_split(sample_eval):
    dev = eval_answers.select_split(sample_eval, "dev")
    test = eval_answers.select_split(sample_eval, "test")
    assert len(dev) + len(test) == len(sample_eval)


def test_analyze_answers_breakdown_and_cases():
    from src.eval import analyze_answers as an

    url_of = {"c-gold": "https://x/gold", "c-other": "https://x/other"}
    gold = {"Q1": {"https://x/gold"}, "Q2": {"https://x/gold"}, "O1": set()}

    def row(qid, cond, answerable, abstained, reason=None, hits=("c-other",), cit=None, nli=None):
        return {"qid": qid, "q_type": "exact" if answerable else "out_of_scope", "condition": cond,
                "answerable": answerable, "abstained": abstained, "abstain_reason": reason,
                "question": "q", "answer": "a", "citations": [], "retrieved": [[h, 1.0] for h in hits],
                "citation_accuracy": cit, "faithfulness_nli": nli, "faithfulness_judge": None}

    rows = [
        row("Q1", "verify", True, True, "model_insufficient", hits=("c-other",)),       # retrieval miss
        row("Q2", "verify", True, True, "no_supported_sentences", hits=("c-gold",)),    # over-abstention
        row("Q2", "no_verify", True, False, hits=("c-gold",), cit=0.0, nli=0.2),        # citation + hallucination
        row("O1", "no_verify", False, False, nli=1.0),                                  # missed abstention
    ]
    assert an.abstain_breakdown(rows, url_of, gold) == {"miss/model_insufficient": 1, "hit/no_supported_sentences": 1}
    cats = sorted((c["qid"], c["category"]) for c in an.classify_errors(rows, url_of, gold))
    assert cats == [("O1", "missed_abstention"), ("Q2", "citation_error"),
                    ("Q2", "hallucination"), ("Q2", "over_abstention")]
