import csv

import pandas as pd
import pytest

from src.common.io import write_jsonl
from src.data import (
    build_corpus,
    check_qa_alignment,
    clean,
    combine_candidates,
    make_eval_candidates,
    merge_eval,
)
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


def test_dedup_by_page_chunk_keeps_newest():
    df = clean.dedup_by_page_chunk(clean.add_normalized_url(raw_df()))
    first = df[(df["doc_id"] == "https://www.uscis.gov/i-485") & (df["chunk_num"] == 0)]
    assert list(first["id"]) == ["2"]


def test_strip_nav_boilerplate():
    assert clean.strip_nav_boilerplate(NAV + BODY).startswith("Use Form I-485")
    assert clean.strip_nav_boilerplate(BODY) == BODY


def test_dedup_by_page_chunk_handles_missing_and_mixed_dates():
    df = clean.add_normalized_url(raw_df().iloc[:2].copy())
    df["created_at"] = [None, "June 1, 2025"]          # missing vs. a different format
    assert list(clean.dedup_by_page_chunk(df)["id"]) == ["2"]
    df["created_at"] = ["2025-06-01T00:00:00Z", "05/01/2025"]
    assert list(clean.dedup_by_page_chunk(df)["id"]) == ["1"]
    df["created_at"] = ["not a date", float("nan")]   # nothing parses -> deterministic tie-break
    assert len(clean.dedup_by_page_chunk(df)) == 1


def test_strip_nav_real_layout():
    real = (
        "Skip to main content\nAn official website of the United States government\xa0 Here's how you know\n"
        "Español\n Multilingual Resources\n\t\nSign In\nTopics\nForms\nNewsroom\nCitizenship\nGreen Card\n"
        "Laws\nTools\nMain navigation\nSkip to main content\nForms\nAll Forms\nBreadcrumb\n"
        "Home Forms All Forms Application for Employment Authorization\n"
        "I-765, Application for Employment Authorization\nAlert Type info\n\nBody text."
    )
    assert clean.strip_nav_boilerplate(real) == "I-765, Application for Employment Authorization\n\nBody text."
    toc_only = real.split("Main navigation")[0] + "Policy Manual\nContents\nUpdates\nINA\nBook outline for Policy Manual\nVolume 1"
    assert clean.strip_nav_boilerplate(toc_only) == ""
    text = "Alert Type info\nSome body that mentions Skip to main content later."
    assert clean.strip_nav_boilerplate(text) == text


def test_strip_nav_continuation():
    cont = "Part Q - Rescission\nVolume 8 - Admissibility\nBreadcrumb\nHome Policy Manual Volume 7\nChapter 1 - Purpose\nA. Purpose"
    assert clean.strip_nav_continuation(cont) == "Chapter 1 - Purpose\nA. Purpose"
    assert clean.strip_nav_continuation(BODY) == BODY
    assert clean.strip_nav(NAV + BODY).startswith("Use Form I-485")


def test_dedup_by_text_prefers_specific_canonical_page():
    df = clean.add_normalized_url(pd.DataFrame([
        dict(id="x", url="https://www.uscis.gov/book/export/html/1", content=BODY, chunk_num=7, total_chunks=500),
        dict(id="y", url="https://www.uscis.gov/policy-manual/volume-7-part-a-chapter-1", content=BODY,
             chunk_num=3, total_chunks=13),
    ]))
    assert list(clean.dedup_by_text(df)["id"]) == ["y"]


FOOTER = (
    "Last Reviewed/Updated:\n04/02/2025\nWas this page helpful?\nYes \nNo\nReturn to top\nTopics\nForms\n"
    "Newsroom\nCitizenship\nGreen Card\nLaws\nTools\nContact USCIS\nAgency description\n\nUSCIS.gov\n\n"
    "An official website of the U.S. Department of Homeland Security\n\nImportant links\nAbout USCIS\n"
    "Accessibility\nBudget and Performance\nDHS Components\nFreedom of Information Act\nNo FEAR Act Data\n"
    "Privacy and Legal Disclaimers\nSite Map\nOffice of the Inspector General\nThe White House\nUSA.gov"
)


def test_strip_page_footer():
    assert clean.strip_page_footer(BODY + "\n" + FOOTER) == BODY.rstrip()
    # footer cut off mid-line by the chunker
    assert clean.strip_page_footer(BODY + "\n" + FOOTER[:FOOTER.index("Site Map") + 4]) == BODY.rstrip()
    # a chunk that is only the tail of a footer
    assert clean.strip_page_footer(FOOTER[FOOTER.index("USCIS.gov"):]) == ""
    # customer-survey popup after the footer
    popup = ("\nYour Opinion Matters\n\nThank you for visiting the USCIS website. We would like to invite you.\n\n"
             "This survey is designed to measure your entire experience.\nNo, thanks\nYes, I'll Give Feedback")
    assert clean.strip_page_footer(BODY + "\n" + FOOTER + popup) == BODY.rstrip()
    # "Return to top" inside the body (FAQ pages) is not a footer
    faq = "Q1: Can I file?\nA1: Yes.\nReturn to top\nQ2: When?\nA2: Later."
    assert clean.strip_page_footer(faq) == faq
    # no footer -> unchanged, even if the body ends with footer-like words
    assert clean.strip_page_footer(BODY) == BODY
    text = "File these forms:\nForms\nTools"
    assert clean.strip_page_footer(text) == text


def test_clean_pipeline_end_to_end():
    out = clean.clean(raw_df(), min_chars=50, verbose=False)
    assert len(out) == 1
    assert not out["content"].iloc[0].startswith("Skip to main content")


def test_filters():
    df = clean.add_normalized_url(raw_df())
    assert set(build_corpus.filter_core(df)["id"]) == {"1", "2", "3"}
    assert set(build_corpus.filter_candidates(df)["id"]) == {"1", "2", "4"}


def test_filters_policy_manual_and_spanish():
    df = clean.add_normalized_url(pd.DataFrame([
        dict(id="pm7", url="https://www.uscis.gov/policy-manual/volume-7-part-a-chapter-1", title="Ch 1", content="x"),
        dict(id="pm10", url="https://www.uscis.gov/policy-manual/volume-10", title="Vol 10", content="x"),
        dict(id="pm1", url="https://www.uscis.gov/policy-manual/volume-1-part-a", title="Vol 1", content="x"),
        dict(id="es", url="https://www.uscis.gov/es/green-card", title="Tarjeta", content="Formulario I-485"),
    ]))
    assert set(build_corpus.filter_core(df)["id"]) == {"pm7", "pm10"}
    assert build_corpus.filter_candidates(df).empty


def test_exclude_blank_form_pdfs():
    base = "https://www.uscis.gov/sites/default/files/document/forms/"
    blank = ["i-485.pdf", "i-765.pdf", "i-485supa.pdf", "i-485supj.pdf", "i-765v.pdf", "i-765ws.pdf"]
    instr = ["i-485instr.pdf", "i-765instr.pdf", "i-765vinstr.pdf", "i-485supainstr.pdf", "i-485supjinstr.pdf"]
    names = blank + instr
    df = clean.add_normalized_url(pd.DataFrame(
        [dict(id=n, url=base + n, title="PDF Document", content="Form I-485 text") for n in names]))
    kept = build_corpus.exclude_docs(build_corpus.filter_core(df))
    assert set(kept["id"]) == set(instr)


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


def test_time_sensitive_modes():
    row = {"question": "What is the I-485 filing fee?", "answer": "$1,440", "time_sensitive": False}
    assert check_qa_alignment.is_time_sensitive(row, "content")
    assert not check_qa_alignment.is_time_sensitive(row, "flag")
    rule = {"question": "When can I file Form I-485?", "answer": "When a visa is available.",
            "time_sensitive": True}
    assert not check_qa_alignment.is_time_sensitive(rule, "content")
    assert check_qa_alignment.is_time_sensitive(rule, "flag")


def test_classify_q_type():
    cls = check_qa_alignment.classify_q_type
    assert cls("Can I file Form I-765 with my I-485?", "") == "cross_form"
    assert cls("What is Form I-485 used for?", "") == "exact"
    assert cls("How do I become a permanent resident through marriage?", "unrelated text") == "paraphrase"


def test_select_candidates_evidence_and_page_cap(tmp_path):
    page = "https://www.uscis.gov/i-485"
    chunks = [
        dict(chunk_id="c1", doc_id=page, title="t", url=page, section="", text="Form I-485 asks about eligibility"),
        dict(chunk_id="c2", doc_id=page, title="t", url=page, section="",
             text="You may file Form I-485 when an immigrant visa is immediately available to you"),
    ]
    qa = [dict(qa_id=f"q{i}", question=f"When can I file Form I-485 case {i}?",
               answer="You may file when an immigrant visa is immediately available.",
               url=page + "/", time_sensitive=True, review_status="draft", split="train")
          for i in range(5)]
    qa.append(dict(qa_id="fee", question="What is the I-485 fee?", answer="$1,440", url=page))
    rows, counts = check_qa_alignment.select_candidates(qa, chunks, "A", n=10, per_page=3)
    assert counts["relevant_url_matched"] == 6 and counts["after_time_filter_content"] == 5
    assert len(rows) == 3 and [r["qid"] for r in rows] == ["A-001", "A-002", "A-003"]
    assert rows[0]["source_chunk_id"].split("|")[0] == "c2"
    assert rows[0]["source"] == "nshportun/usa-immigration-law-qa:q0"

    check_qa_alignment.write_candidates_csv(rows, tmp_path / "c.csv")
    for row in csv.DictReader(open(tmp_path / "c.csv", encoding="utf-8")):
        assert row["keep"] == ""
    items = merge_eval.csv_to_items(tmp_path / "c.csv")
    assert items == []  # nothing kept until reviewed
def test_sample_chunks_stratified_by_page(sample_chunks):
    # the sample has 5 chunks on 4 pages: the first 4 draws must be 4 different pages
    picked = make_eval_candidates.sample_chunks(sample_chunks, 4, seed=42)
    assert len({c["doc_id"] for c in picked}) == 4


def test_candidate_prompt_mentions_chunk_and_rules(sample_chunks):
    prompt = make_eval_candidates.build_prompt(sample_chunks[1])
    assert sample_chunks[1]["text"] in prompt
    assert "paraphrase" in prompt and "fees" in prompt and "JSON" in prompt


def test_parse_response_robust(sample_chunks):
    chunk = sample_chunks[0]
    assert make_eval_candidates.parse_response("sorry, I cannot help", chunk) == []
    assert make_eval_candidates.parse_response("[not json", chunk) == []
    raw = ('Here you go:\n[{"q_type": "exact", "question": "Q1?", "reference_answer": "A1"},'
           ' {"q_type": "bogus", "question": "Q2?"}, {"q_type": "paraphrase", "question": ""}]\nThanks!')
    rows = make_eval_candidates.parse_response(raw, chunk)
    assert len(rows) == 1
    assert rows[0]["source_chunk_id"] == chunk["chunk_id"] and rows[0]["answerable"] is True


def test_candidates_csv_roundtrip_through_convert(tmp_path, sample_chunks, mock_llm):
    mock_llm.default = '[{"q_type": "exact", "question": "What is Form I-485 for?", "reference_answer": "x"}]'
    rows = make_eval_candidates.draft_questions(sample_chunks[:2], name="C")
    for r in rows:
        r["keep"] = "y"
    make_eval_candidates.write_csv(rows, tmp_path / "c.csv")
    items = merge_eval.csv_to_items(tmp_path / "c.csv")
    assert [i["qid"] for i in items] == ["C-001", "C-002"]
    assert merge_eval.validate_items(items, {c["doc_id"] for c in sample_chunks}) == []


def test_combine_candidates_sources_dedup_flags_and_convert(tmp_path, sample_chunks):
    c0, c1 = sample_chunks[0], sample_chunks[1]
    base = dict(answerable="True", reference_answer="x", keep="", notes="")
    external = [dict(base, qid="A-001", question="What is Form I-485 used for?", q_type="exact",
                     gold_urls=c0["url"], source_chunk_id=c0["chunk_id"],
                     source="nshportun/usa-immigration-law-qa:qa-1", notes="evidence=1.0")]
    llm_rows = [
        # near-duplicate of the external question -> dropped
        dict(base, qid="A-001", question="What is Form I-485 used for ?", q_type="exact",
             gold_urls=c0["url"], source_chunk_id=c0["chunk_id"]),
        # kept; yes/no -> flagged; qid collides with external and must be renumbered
        dict(base, qid="A-002", question="Can I work while my green card case is pending?",
             q_type="paraphrase", gold_urls=c1["url"], source_chunk_id=c1["chunk_id"]),
    ]
    oos_path = tmp_path / "oos.tsv"
    oos_path.write_text("# comment\n\nHow do I renew my U.S. passport?\tcorpus: 0 hits\n",
                        encoding="utf-8")
    rows, dropped = combine_candidates.combine(
        external, llm_rows, combine_candidates.read_oos(oos_path),
        {c["chunk_id"]: c["text"] for c in sample_chunks}, name="A")

    assert [r["qid"] for r in rows] == ["A-001", "A-002", "A-003"]
    assert [r["source"] for r in rows] == ["external:qa-1", "llm", "manual"]
    assert len(dropped) == 1 and all(r["keep"] == "" for r in rows)
    assert rows[0]["notes"] == "evidence=1.0"  # external notes untouched
    assert "CHECK:" in rows[1]["notes"] and "yes/no question" in rows[1]["notes"]
    oos = rows[2]
    assert (oos["q_type"], oos["answerable"], oos["gold_urls"], oos["source_chunk_id"]) == (
        "out_of_scope", "no", "", "")

    path = tmp_path / "combined.csv"
    check_qa_alignment.write_candidates_csv([dict(r, keep="y") for r in rows], path)
    with open(path, encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == make_eval_candidates.CSV_COLUMNS + ["source"]
    items = merge_eval.csv_to_items(path)
    assert merge_eval.validate_items(items, {c["doc_id"] for c in sample_chunks}) == []
    assert [i["answerable"] for i in items] == [True, True, False]

    md = combine_candidates.review_markdown(rows, dropped, {c["chunk_id"]: c for c in sample_chunks})
    assert "Dropped LLM near-duplicates" in md and c0["text"][:50] in md


def test_parse_response_normalizes_typographic_chars():
    from src.data import make_eval_candidates as mec

    raw = '[{"q_type": "exact", "question": "When can I file Form I\u2011765 with the I\u2011485?", "reference_answer": "It\u2019s allowed."}]'
    rows = mec.parse_response(raw, {"chunk_id": "c1", "url": "https://www.uscis.gov/x"})
    assert rows[0]["question"] == "When can I file Form I-765 with the I-485?"
    assert rows[0]["reference_answer"] == "It's allowed."
