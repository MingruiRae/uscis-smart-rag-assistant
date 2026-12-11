"""Check whether ``nshportun/usa-immigration-law-qa`` can be used as our eval set.  Owner: [A]

Questions to answer (print a short report and save results/qa_alignment.json):
  * how many Q&A items mention I-485 / I-765 / adjustment of status / work permit
  * whether those items carry source URLs, and how many normalize to a doc_id in
    our chunks.jsonl
  * 10 example matched / unmatched items

If coverage is poor, the team falls back to LLM-drafted questions
(make_eval_candidates.py) + human review.

The ``candidates`` subcommand turns the matched items into a review CSV in the
format ``merge_eval convert`` reads (make_eval_candidates.CSV_COLUMNS + ``source``):
  1. relevant items whose source page is in our corpus (same rule as the report);
  2. drop time-sensitive items (``--time-filter content`` = our fee/date/processing-time
     rule, ``flag`` = the dataset's ``time_sensitive`` field);
  3. find the best-supporting chunk(s) on the page by lexical overlap with the answer;
  4. pick ~``--n`` items, at most ``--per-page`` per page, best evidence first.

Dataset notes (inspected 2026-12): splits train (16,065) + test (993); one
``source_url`` string per row, never empty. About half the rows share a placeholder
URL pointing at another HF dataset, and a few hundred hold local PDF paths
(``v1/data_raw/...``). Neither names a web page, so neither counts as a usable URL.

Usage:
    python -m src.data.check_qa_alignment --chunks data/processed/chunks.jsonl
    python -m src.data.check_qa_alignment candidates --chunks data/processed/chunks.jsonl \
        --name A --n 30 --out data/eval/candidates_A.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.common.io import DEFAULT_CHUNKS, RESULTS_DIR, ROOT, load_chunks
from src.common.seed import DEFAULT_SEED, set_seed
from src.common.urls import normalize_url

QA_DATASET = "nshportun/usa-immigration-law-qa"
RELEVANT_PATTERN = re.compile(
    r"\bI[-\s]?(485|765)\b|adjust(ment)? of status|employment authorization|work permit|\bEAD\b",
    re.IGNORECASE,
)
# Hosts whose URLs are dataset placeholders rather than source pages.
PLACEHOLDER_HOSTS = {"huggingface.co"}
N_EXAMPLES = 10
SAMPLE_TEXT_CHARS = 300


def is_relevant(text: str) -> bool:
    """True if a Q&A item's text concerns I-485 / I-765 topics."""
    return bool(RELEVANT_PATTERN.search(text or ""))


def page_url(raw: str) -> str:
    """Normalized URL if ``raw`` names a real web page, else ``""``.

    Local file paths (no scheme) and placeholder hosts are rejected.
    """
    raw = (raw or "").strip()
    if not raw.lower().startswith(("http://", "https://")):
        return ""
    url = normalize_url(raw)
    host = urlsplit(url).netloc
    if not host or host in PLACEHOLDER_HOSTS:
        return ""
    return url


def _load_hf():
    from datasets import load_dataset  # heavy import, only needed when running the CLI

    return load_dataset(QA_DATASET)


def load_qa(dataset: Any = None) -> list[dict]:
    """Return every Q&A row (all splits) as a dict.

    Each row keeps the dataset's own fields and adds ``url`` (alias of
    ``source_url``, the key :func:`alignment_report` reads) and ``split``.
    Pass an already loaded ``DatasetDict`` to avoid a second load.
    """
    dataset = dataset if dataset is not None else _load_hf()
    rows = []
    for split, ds in dataset.items():
        for r in ds:
            rows.append(dict(r, url=r.get("source_url") or "", split=split))
    return rows


def inspect_dataset(dataset: Any, n_samples: int = 3) -> None:
    """Print splits, row counts, field types and a few truncated sample rows."""
    print(f"== {QA_DATASET} ==")
    for split, ds in dataset.items():
        print(f"split {split}: {len(ds):,} rows")
    first = next(iter(dataset.values()))
    print("fields:")
    for name, feat in first.features.items():
        print(f"  {name}: {feat}")
    print(f"{n_samples} sample rows:")
    for i in range(min(n_samples, len(first))):
        row = {k: (v if len(str(v)) <= SAMPLE_TEXT_CHARS else str(v)[:SAMPLE_TEXT_CHARS] + "...")
               for k, v in first[i].items()}
        print(json.dumps(row, ensure_ascii=False, indent=2, default=str))

    urls = [r for ds in dataset.values() for r in ds["source_url"]]
    hosts = Counter(urlsplit((u or "").strip()).netloc or "<no host>" for u in urls)
    print("source_url hosts:", hosts.most_common(8))
    print(f"source_url: {sum(not (u or '').strip() for u in urls)} empty, "
          f"{sum(bool(page_url(u)) for u in urls):,} usable page URLs, "
          f"{len(set(urls)):,} distinct values")


def alignment_report(qa_rows: list[dict], our_doc_ids: set[str]) -> dict:
    """Return counts {total, relevant, with_url, url_matched} plus example rows.

    * relevant: :func:`is_relevant` on question + answer.
    * with_url: relevant items whose ``url`` is a real page (see :func:`page_url`).
    * url_matched: relevant items whose normalized URL is a doc_id in our corpus.
    * match_rate: url_matched / relevant.
    * url_matched_any: items of any topic whose URL is in our corpus (their source
      page is in scope even when the text does not name a form).
    """
    relevant = with_url = matched = matched_any = 0
    matched_pages: set[str] = set()
    unmatched_urls: Counter[str] = Counter()
    ex_matched: list[dict] = []
    ex_unmatched: list[dict] = []

    for r in qa_rows:
        url = page_url(r.get("url") or r.get("source_url") or "")
        in_corpus = bool(url) and url in our_doc_ids
        matched_any += in_corpus
        if not is_relevant(f"{r.get('question', '')} {r.get('answer', '')}"):
            continue
        relevant += 1
        with_url += bool(url)
        example = {"qa_id": r.get("qa_id"), "question": r.get("question"),
                   "raw_url": r.get("url") or r.get("source_url"), "url": url}
        if in_corpus:
            matched += 1
            matched_pages.add(url)
            if len(ex_matched) < N_EXAMPLES:
                ex_matched.append(example)
        else:
            if url:
                unmatched_urls[url] += 1
            if len(ex_unmatched) < N_EXAMPLES:
                ex_unmatched.append(example)

    return {
        "total": len(qa_rows),
        "relevant": relevant,
        "with_url": with_url,
        "url_matched": matched,
        "match_rate": round(matched / relevant, 4) if relevant else 0.0,
        "url_matched_pages": len(matched_pages),
        "url_matched_any": matched_any,
        "corpus_pages": len(our_doc_ids),
        "top_unmatched_urls": unmatched_urls.most_common(N_EXAMPLES),
        "examples": {"matched": ex_matched, "unmatched": ex_unmatched},
    }


# --------------------------------------------------------------------------
# Eval candidates from matched items
# --------------------------------------------------------------------------

# Our definition of time-sensitive (CLAUDE.md / GUIDE.md section 5): fees, processing
# times, specific dates or years, "latest"/"current" policy.
TIME_SENSITIVE_PATTERN = re.compile(
    r"\$\s?\d|\bfees?\b|filing cost|processing times?|\b(19|20)\d{2}\b|\bas of\b"
    r"|\bcurrent(ly)?\b|\blatest\b|\brecent(ly)?\b|\bnew (rule|policy)\b|\beffective (on|date)\b"
    r"|\b(january|february|march|april|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
FORM_485 = re.compile(r"\bI[-\s]?485\b|\badjust(ment|ing)?\b|green card|permanent resid",
                      re.IGNORECASE)
FORM_765 = re.compile(r"\bI[-\s]?765\b|employment authorization|work (permit|authorization)"
                      r"|authorized to work|\bEAD\b", re.IGNORECASE)
# Official topic wording; a question using it is "exact", not "paraphrase".
PAGE_TERMS = re.compile(r"adjust(ment)? of status|employment authorization|\bEAD\b", re.IGNORECASE)
STRUCTURE_QUESTION = re.compile(r"\bchapter\b|\bvolume\b|policy manual|where can i find", re.IGNORECASE)
FORM_NUMBER = re.compile(r"\bI[-\s]?(485|765)\b", re.IGNORECASE)
STOPWORDS = frozenset(
    "a an and are as at be been by can do does for from has have if in is it its may must "
    "not of on or such that the their them then there these they this to under was were "
    "what when which who will with would you your".split()
)
# Lower rank = preferred. The dataset has no "reviewed" value; manual_review_required
# items at least passed its own triage, drafts did not.
REVIEW_RANK = {"reviewed": 0, "verified": 0, "manual_review_required": 1, "draft": 2}
SOURCE_PREFIX = QA_DATASET + ":"
EXTRA_COLUMNS = ["source"]
MIN_EVIDENCE = 0.5   # share of answer content words found in the best chunk
SECOND_CHUNK_RATIO = 0.9  # also record a second chunk scoring >= 90% of the best
VERBATIM_RUN = 5     # question sharing this many consecutive words with the chunk -> exact


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())


def content_words(text: str) -> set[str]:
    """Lowercased word set without stopwords and 1-2 letter tokens."""
    return {w for w in _words(text) if len(w) > 2 and w not in STOPWORDS}


def longest_common_run(a: str, b: str) -> int:
    """Length of the longest run of consecutive words shared by ``a`` and ``b``."""
    wa, wb = _words(a), _words(b)
    best = 0
    prev = [0] * (len(wb) + 1)
    for x in wa:
        cur = [0] * (len(wb) + 1)
        for j, y in enumerate(wb, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def is_time_sensitive(row: dict, mode: str = "content") -> bool:
    """``content``: our regex on question + answer. ``flag``: the dataset field."""
    if mode == "flag":
        value = row.get("time_sensitive")
        return value is True or str(value).strip().lower() == "true"
    return bool(TIME_SENSITIVE_PATTERN.search(f"{row.get('question', '')} {row.get('answer', '')}"))


def matched_items(qa_rows: list[dict], our_doc_ids: set[str]) -> list[dict]:
    """Relevant items whose page URL is in our corpus (``url_matched`` in the report).

    Each returned row is a copy with ``page`` set to the normalized URL.
    """
    out = []
    for r in qa_rows:
        url = page_url(r.get("url") or r.get("source_url") or "")
        if url and url in our_doc_ids and is_relevant(f"{r.get('question', '')} {r.get('answer', '')}"):
            out.append(dict(r, page=url))
    return out


def best_chunks(answer: str, page_chunks: list[dict]) -> list[tuple[str, float]]:
    """Rank a page's chunks by the share of answer content words they contain.

    Returns the best chunk, plus a runner-up scoring >= SECOND_CHUNK_RATIO of it.
    """
    target = content_words(answer)
    if not target or not page_chunks:
        return []
    scored = sorted(
        ((c["chunk_id"], len(target & content_words(c["text"])) / len(target)) for c in page_chunks),
        key=lambda t: (-t[1], t[0]),
    )
    top = scored[:1]
    if len(scored) > 1 and scored[1][1] > 0 and scored[1][1] >= SECOND_CHUNK_RATIO * scored[0][1]:
        top.append(scored[1])
    return [(cid, round(score, 3)) for cid, score in top]


def classify_q_type(question: str, evidence_text: str) -> str:
    """Draft q_type per GUIDE.md section 5 (reviewers correct it).

    cross_form: mentions both the I-485 and the I-765 topic.
    exact: names the form number, uses official topic wording (PAGE_TERMS), or copies
        VERBATIM_RUN+ consecutive words of the evidence chunk.
    paraphrase: otherwise.
    """
    if FORM_485.search(question) and FORM_765.search(question):
        return "cross_form"
    if (FORM_NUMBER.search(question) or PAGE_TERMS.search(question)
            or longest_common_run(question, evidence_text) >= VERBATIM_RUN):
        return "exact"
    return "paraphrase"


def _review_flags(row: dict, evidence_text: str) -> list[str]:
    flags = []
    run = longest_common_run(row["question"], evidence_text)
    if run >= 10:
        flags.append(f"question copies {run} consecutive chunk words")
    q = row["question"].strip().lower()
    if q.startswith(("is ", "are ", "can ", "does ", "do ", "must ", "may ", "should ", "will ")):
        flags.append("yes/no question")
    if not is_relevant(row["question"]):
        flags.append("form/topic only in answer")
    if STRUCTURE_QUESTION.search(row["question"]):
        flags.append("asks about document structure")
    return flags


def select_candidates(
    qa_rows: list[dict],
    chunks: list[dict],
    name: str,
    n: int = 30,
    per_page: int = 3,
    time_filter: str = "content",
    min_evidence: float = MIN_EVIDENCE,
) -> tuple[list[dict], dict[str, int]]:
    """Build review-CSV rows from external QA items that match our corpus.

    Returns ``(rows, counts)``; ``counts`` records how many items survive each step.
    Order is deterministic: best evidence first, then review status, then qa_id;
    pages are filled round-robin so no page exceeds ``per_page``.
    """
    doc_ids = {c["doc_id"] for c in chunks}
    by_page: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_page[c["url"]].append(c)
    text_of = {c["chunk_id"]: c["text"] for c in chunks}

    counts: dict[str, int] = {"loaded": len(qa_rows)}
    items = matched_items(qa_rows, doc_ids)
    counts["relevant_url_matched"] = len(items)
    counts["dataset_flag_time_sensitive"] = sum(is_time_sensitive(r, "flag") for r in items)
    items = [r for r in items if not is_time_sensitive(r, time_filter)]
    counts[f"after_time_filter_{time_filter}"] = len(items)

    seen_q: set[str] = set()
    pool = []
    for r in items:
        key = " ".join(_words(r["question"]))
        if key in seen_q:
            continue
        seen_q.add(key)
        ev = best_chunks(r.get("answer", ""), by_page[r["page"]])
        if ev and ev[0][1] >= min_evidence:
            pool.append((r, ev))
    counts["after_dedup_and_evidence"] = len(pool)

    pool.sort(key=lambda p: (-p[1][0][1], REVIEW_RANK.get(p[0].get("review_status"), 9),
                             p[0].get("qa_id") or ""))
    queues: dict[str, list] = defaultdict(list)
    for p in pool:
        queues[p[0]["page"]].append(p)
    picked: list = []
    for rnd in range(per_page):
        for page in sorted(queues, key=lambda u: (-queues[u][0][1][0][1], u)):
            if len(picked) < n and rnd < len(queues[page]):
                picked.append(queues[page][rnd])
    counts["selected"] = len(picked)

    rows = []
    for i, (r, ev) in enumerate(picked, 1):
        ev_text = text_of[ev[0][0]]
        flags = _review_flags(r, ev_text)
        notes = f"evidence={'|'.join(str(s) for _, s in ev)}; {r.get('split')}; "                 f"{r.get('answer_type')}; {r.get('review_status')}"
        rows.append({
            "qid": f"{name}-{i:03d}",
            "question": r["question"].strip(),
            "q_type": classify_q_type(r["question"], ev_text),
            "gold_urls": r["page"],
            "answerable": "True",
            "reference_answer": (r.get("answer") or "").strip(),
            "source_chunk_id": "|".join(cid for cid, _ in ev),
            "keep": "",
            "notes": notes + (f"; CHECK: {', '.join(flags)}" if flags else ""),
            "source": SOURCE_PREFIX + str(r.get("qa_id")),
        })
    return rows, counts


def write_candidates_csv(rows: list[dict], path: str | Path) -> None:
    """Write rows with make_eval_candidates' columns plus EXTRA_COLUMNS."""
    from src.data.make_eval_candidates import CSV_COLUMNS  # one column list for both sources

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = CSV_COLUMNS + EXTRA_COLUMNS
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})


def main_candidates(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="check_qa_alignment candidates",
        description="Write a review CSV of eval candidates from matched external QA items.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--name", required=True, help="reviewer name, used in qids")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--per-page", type=int, default=3)
    parser.add_argument("--time-filter", choices=("content", "flag"), default="content",
                        help="content: our fee/date regex; flag: dataset time_sensitive field")
    parser.add_argument("--min-evidence", type=float, default=MIN_EVIDENCE)
    parser.add_argument("--out", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    set_seed(args.seed)

    chunks = load_chunks(args.chunks)
    qa_rows = load_qa()
    report = alignment_report(qa_rows, {c["doc_id"] for c in chunks})
    rows, counts = select_candidates(qa_rows, chunks, args.name, args.n, args.per_page,
                                     args.time_filter, args.min_evidence)
    assert counts["relevant_url_matched"] == report["url_matched"], "out of sync with report"
    out = args.out or ROOT / f"data/eval/candidates_{args.name}.csv"
    write_candidates_csv(rows, out)
    print("[candidates] counts:", json.dumps(counts))
    print("[candidates] q_type:", dict(Counter(r["q_type"] for r in rows)))
    print("[candidates] per page:")
    for url, k in Counter(r["gold_urls"] for r in rows).most_common():
        print(f"  {k}  {url}")
    print(f"[candidates] wrote {len(rows)} rows to {out}")


def main() -> None:
    if sys.argv[1:2] == ["candidates"]:
        main_candidates(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description="Check Q&A dataset alignment with our corpus.")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS),
                        help="corpus chunks.jsonl (default: sample data)")
    parser.add_argument("--out", default=str(RESULTS_DIR / "qa_alignment.json"))
    args = parser.parse_args()

    doc_ids = {c["doc_id"] for c in load_chunks(args.chunks)}
    dataset = _load_hf()
    inspect_dataset(dataset)

    report = alignment_report(load_qa(dataset), doc_ids)
    print(f"\n== alignment vs {args.chunks} ({len(doc_ids):,} pages) ==")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=2))
    for kind in ("matched", "unmatched"):
        print(f"example {kind}:")
        for ex in report["examples"][kind][:5]:
            print(f"  {ex['url'] or ex['raw_url']}  | {ex['question'][:100]}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
