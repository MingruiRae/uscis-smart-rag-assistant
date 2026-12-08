import csv

import pandas as pd
import pytest

from src.common.io import write_jsonl
from src.data import build_corpus, check_qa_alignment, clean, make_eval_candidates, merge_eval
from tests.conftest import todo

NAV = (
    "Skip to main content An official website of the United States government Here's how you know "
    "Multilingual Resources Topics Forms Newsroom Citizenship Green Card Laws Tools "
)
BODY = "Use Form I-485 to apply for lawful permanent resident status if you are in the United States. " * 3


def raw_df() -> pd.DataFrame:
    """Tiny raw-format frame with the known data problems."""
    base = dict(immigration_category="General", document_type="form",
                section="Overview", source="uscis", total_chunks=2, last_updated="2025-05-01")
    t485 = dict(base, title="I-485, Application to Adjust Status")
    rows = [
        dict(id="1", url="https://www.uscis.gov/i-485", content=NAV + BODY, chunk_num=0,
             created_at="2025-05-01", **t485),
        # same page, trailing slash, newer crawl -> should win over id 1
        dict(id="2", url="https://www.uscis.gov/i-485/", content=NAV + BODY, chunk_num=0,
             created_at="2025-06-01", **t485),
        dict(id="3", url="https://www.uscis.gov/i-485", content="Too short.", chunk_num=1,
             created_at="2025-05-01", **t485),
        # different page, identical text -> removed by text-hash dedup
        dict(id="4", url="https://www.uscis.gov/other", content=BODY, chunk_num=0,
             created_at="2025-05-01", title="Other page", **base),
    ]
    return pd.DataFrame(rows)


def test_add_normalized_url():
    df = clean.add_normalized_url(raw_df())
    assert df["doc_id"].nunique() == 2


def test_text_hash_ignores_case_and_whitespace():
    assert clean.text_hash("A  b\nC") == clean.text_hash("a b c")


@todo("A", "clean.dedup_by_page_chunk")
def test_dedup_by_page_chunk_keeps_newest():
    df = clean.dedup_by_page_chunk(clean.add_normalized_url(raw_df()))
    first = df[(df["doc_id"] == "https://www.uscis.gov/i-485") & (df["chunk_num"] == 0)]
    assert list(first["id"]) == ["2"]


@todo("A", "clean.strip_nav_boilerplate")
def test_strip_nav_boilerplate():
    assert clean.strip_nav_boilerplate(NAV + BODY).startswith("Use Form I-485")
    assert clean.strip_nav_boilerplate(BODY) == BODY


@todo("A", "clean pipeline")
def test_clean_pipeline_end_to_end():
    out = clean.clean(raw_df(), min_chars=50, verbose=False)
    assert len(out) == 1
    assert not out["content"].iloc[0].startswith("Skip to main content")


@todo("A", "build_corpus.filter_core / filter_candidates")
def test_filters():
    df = clean.add_normalized_url(raw_df())
    assert set(build_corpus.filter_core(df)["id"]) == {"1", "2", "3"}
    assert set(build_corpus.filter_candidates(df)["id"]) == {"1", "2", "4"}


def test_to_chunk_records_contract():
    df = clean.add_normalized_url(raw_df())
    from src.common.schema import validate_chunk

    recs = build_corpus.to_chunk_records(df)
    assert all(validate_chunk(r) == [] for r in recs)
    assert recs[1]["chunk_id"] == "2" and recs[1]["url"] == "https://www.uscis.gov/i-485"


def test_qa_relevance_pattern():
    assert check_qa_alignment.is_relevant("How long does an I-765 take?")
    assert check_qa_alignment.is_relevant("adjustment of status interview")
    assert not check_qa_alignment.is_relevant("How do I renew my passport?")


@todo("A", "check_qa_alignment.alignment_report")
def test_alignment_report():
    qa = [{"question": "What is I-485?", "answer": "...", "url": "https://www.uscis.gov/i-485/"},
          {"question": "Passport renewal?", "answer": "...", "url": "https://travel.state.gov/x"}]
    report = check_qa_alignment.alignment_report(qa, {"https://www.uscis.gov/i-485"})
    assert report["relevant"] == 1 and report["url_matched"] == 1


def test_sample_chunks_is_deterministic_and_disjoint(sample_chunks):
    a = make_eval_candidates.sample_chunks(sample_chunks, 2, seed=42, offset=0)
    b = make_eval_candidates.sample_chunks(sample_chunks, 2, seed=42, offset=2)
    assert a == make_eval_candidates.sample_chunks(sample_chunks, 2, seed=42, offset=0)
    assert not {c["chunk_id"] for c in a} & {c["chunk_id"] for c in b}


@todo("C", "make_eval_candidates.build_prompt / parse_response")
def test_draft_questions_with_mock_llm(sample_chunks, mock_llm):
    mock_llm.default = (
        '```json\n[{"q_type": "exact", "question": "What is Form I-485?", "reference_answer": "x"},'
        ' {"q_type": "paraphrase", "question": "How do I get a green card here?", "reference_answer": "y"}]\n```'
    )
    rows = make_eval_candidates.draft_questions(sample_chunks[:1], name="A")
    assert [r["qid"] for r in rows] == ["A-001", "A-002"]
    assert rows[0]["gold_urls"] == [sample_chunks[0]["url"]]
    assert len(mock_llm.prompts) == 1


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=make_eval_candidates.CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_convert_and_merge(tmp_path, sample_chunks):
    row = dict(qid="A-001", question="What is Form I-765?", q_type="exact",
               gold_urls="https://www.uscis.gov/I-765/", answerable="True",
               reference_answer="EAD", source_chunk_id="sample-002", keep="y", notes="")
    dropped = dict(row, qid="A-002", keep="n")
    _write_csv(tmp_path / "c.csv", [row, dropped])
    items = merge_eval.csv_to_items(tmp_path / "c.csv")
    assert len(items) == 1 and items[0]["gold_urls"] == ["https://www.uscis.gov/i-765"]

    write_jsonl(items, tmp_path / "eval_part_A.jsonl")
    write_jsonl([dict(items[0], qid="B-001")], tmp_path / "eval_part_B.jsonl")
    doc_ids = {c["doc_id"] for c in sample_chunks}
    merged = merge_eval.merge_parts([tmp_path / "eval_part_B.jsonl", tmp_path / "eval_part_A.jsonl"], doc_ids)
    assert [m["qid"] for m in merged] == ["A-001", "B-001"]
    assert merge_eval.summarize(merged)["exact"] == 2


def test_merge_rejects_duplicates_and_unknown_urls(tmp_path, sample_eval):
    write_jsonl(sample_eval, tmp_path / "eval_part_A.jsonl")
    write_jsonl(sample_eval[:1], tmp_path / "eval_part_B.jsonl")
    with pytest.raises(ValueError, match="duplicate qids"):
        merge_eval.merge_parts([tmp_path / "eval_part_A.jsonl", tmp_path / "eval_part_B.jsonl"])
    with pytest.raises(ValueError, match="not in corpus"):
        merge_eval.merge_parts([tmp_path / "eval_part_A.jsonl"], known_doc_ids=set())
