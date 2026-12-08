from src.common.io import read_jsonl, write_jsonl
from src.common.schema import validate_chunk, validate_eval_item
from src.common.urls import normalize_url


def test_normalize_url_variants_collapse():
    variants = [
        "https://www.uscis.gov/i-485",
        "https://www.uscis.gov/i-485/",
        "http://www.uscis.gov/I-485",
        "https://WWW.USCIS.GOV/i-485?utm_source=x#top",
        " www.uscis.gov//i-485/ ",
    ]
    assert {normalize_url(v) for v in variants} == {"https://www.uscis.gov/i-485"}


def test_normalize_url_root_and_empty():
    assert normalize_url("https://www.uscis.gov/") == "https://www.uscis.gov/"
    assert normalize_url("") == ""


def test_sample_chunks_match_contract(sample_chunks):
    assert len(sample_chunks) == 5
    for c in sample_chunks:
        assert validate_chunk(c) == []
        assert c["doc_id"] == normalize_url(c["url"])


def test_sample_eval_matches_contract(sample_eval, sample_chunks):
    doc_ids = {c["doc_id"] for c in sample_chunks}
    assert {e["q_type"] for e in sample_eval} >= {"exact", "paraphrase", "cross_form", "out_of_scope"}
    for e in sample_eval:
        assert validate_eval_item(e) == []
        assert all(u in doc_ids for u in e["gold_urls"])


def test_validate_eval_item_catches_errors():
    bad = {"qid": "x", "question": "q", "q_type": "weird", "gold_urls": [], "answerable": True,
           "reference_answer": ""}
    errors = validate_eval_item(bad)
    assert any("q_type" in e for e in errors)
    assert any("gold url" in e for e in errors)


def test_jsonl_roundtrip(tmp_path):
    rows = [{"a": 1, "b": "é"}, {"a": 2, "b": "x"}]
    path = tmp_path / "sub/x.jsonl"
    assert write_jsonl(rows, path) == 2
    assert read_jsonl(path) == rows
