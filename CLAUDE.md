# CLAUDE.md — USCIS Smart RAG Assistant

Course project for Northeastern CS 5100 (Foundations of AI). Team of 3 ([A], [B], [C]).
Proposal: `docs/proposal.docx`.

## Project

A RAG system for USCIS forms **I-485** (adjust status / green card) and **I-765** (employment authorization).

**Research question:** How do BM25, dense retrieval, and hybrid retrieval (RRF) affect retrieval
accuracy (Recall@5, MRR, latency) and answer reliability?

Components:
- **(A) Document retrieval:** BM25, dense (sentence-transformers + FAISS), hybrid RRF, cross-encoder rerank.
- **(B) RAG QA with citations:** top-5 chunks → LLM answers only from context, cites `[chunk_id]`.
- **(C) Evidence verification and abstention:** retrieval-score threshold plus sentence-level NLI.

The system gives **general information only, never legal advice**. Every UI answer shows a disclaimer.

Pipeline:
```
raw HF data → clean.py (normalize/dedup/strip nav) → build_corpus.py (I-485/I-765 filter) → chunks.jsonl
→ bm25 / dense / hybrid (+ rerank) → eval_retrieval.py (Recall@5, MRR, latency, by q_type)
→ generate.py (top-5, [chunk_id] citations) → verify.py (threshold + NLI)
→ eval_answers.py (faithfulness, citation accuracy, abstention; with vs. without verify)
→ app/streamlit_app.py → report
```

## Hard constraints

- Written from scratch. Do not reuse code from earlier projects.
- **CPU only, no GPU.** Run only small models locally: embeddings, reranker, NLI.
  Answer generation and LLM-as-judge go through Gemini API (paid tier for final experiments; Groq supported as an alternative provider).
- **LLM access goes only through `src/rag/llm.py: generate(prompt)`.** It uses an
  OpenAI-compatible client, reads provider/base_url/model/key from `.env`, and retries
  with backoff on rate limits.
  Call it as `from src.rag import llm; llm.generate(...)`, never `from src.rag.llm import generate`,
  so tests can mock it.
- **Every LLM call is cached on disk** (`src/rag/cache.py`, keyed by a hash of
  provider+model+params+prompt). Re-runs must not spend quota.
- **No secrets in code or git.** Keys live only in `.env`, which is gitignored.
- **Fix every random seed** (`src/common/seed.py: set_seed`, CLI `--seed`, default 42).
- **All experiment outputs go to `results/`** as CSV/JSONL/PNG with a `--tag` in the filename.
- Python 3.11. Every script runs from the repo root as `python -m src.<pkg>.<module>` and uses argparse.
- Tests must never call a real API. `tests/conftest.py` blocks the client. Use the `mock_llm` fixture.
- Code, comments and docstrings are in English. README.md and TASKS.md are in Chinese.

## Datasets and known problems

### 1. Corpus: HF `0xrphl/USCIS-knowledge-base-full-website`, `content` subset only
About 99.5k pre-chunked rows from 4,666 USCIS pages, averaging about 1,400 characters.
Fields: `id, url, title, content, created_at, last_updated, immigration_category, document_type,
section, source, chunk_num, total_chunks`.

- **Never download the `embeddings` subset.** It holds OpenAI ada-002 vectors, and we cannot
  encode queries with that model. Re-embed with our own sentence-transformers model.
- **Heavy duplication.** The same page was crawled many times, with inconsistent URLs
  (for example, a trailing slash). Clean it in this order:
  1. normalize the URL;
  2. dedup on (normalized URL, chunk_num), keeping the newest `created_at`;
  3. dedup on text hash.
- **Navigation boilerplate.** Many first chunks start with "Skip to main content An official
  website of the United States government ..." followed by menu text. Remove it with rules.
- **`immigration_category` is 93% "General".** Do not filter on it. Filter by URL, title and
  body keywords instead.
- **Use the dataset's existing chunks.** Do not re-chunk.
- **Snapshot date.** The data was crawled around May–June 2025. Record the date range in
  `data/processed/metadata.json`. Keep time-sensitive questions (fees, processing times)
  out of the eval set.

Corpus scope (`build_corpus.py`):
- **Core set:** pages whose URL or title contains `i-485`, `i-765`, `adjustment-of-status`,
  `employment-authorization` or `green-card`, plus the Policy Manual chapters on adjustment of
  status and employment authorization.
- **Candidate set:** chunks whose text mentions I-485 or I-765.

Count both sets, then choose the scope. The target is a few thousand chunks.

### 2. Evaluation: HF `nshportun/usa-immigration-law-qa`
First check how many items relate to I-485/I-765 and whether their sources match our URLs
(`check_qa_alignment.py`). If they don't match, use the fallback:
1. Generate draft questions from our chunks with the LLM (`make_eval_candidates.py`).
2. Review them by hand.
3. Run `merge_eval.py convert`, then `merge_eval.py merge`.

## Data format contract (shared by all three members)

> **Rule: before changing anything in this section (fields, types, ID or URL conventions,
> or the retriever interface), notify the whole team and get agreement first.** Update this
> file, `src/common/schema.py`, `data/sample/*` and the tests in the same PR.

**`data/processed/chunks.jsonl`** — one JSON object per line:
```json
{"chunk_id": "str", "doc_id": "str", "title": "str", "url": "str", "section": "str", "text": "str"}
```
- `chunk_id` = the dataset's original `id`, as a string.
- `doc_id` = `normalize_url(url)` from `src/common/urls.py`.
- `url` = the same normalized URL. The retrieval hit rule compares it to `gold_urls`.
- `section` = the dataset's `section` field (`""` if missing).
- `text` = the cleaned content, with navigation boilerplate removed.

**`data/eval/eval_set.jsonl`**:
```json
{"qid": "str", "question": "str", "q_type": "exact|paraphrase|cross_form|out_of_scope",
 "gold_urls": ["normalized url", ...], "answerable": true, "reference_answer": "str"}
```
- `out_of_scope` ⇒ `answerable: false` and `gold_urls: []`.
- `gold_urls` must be normalized with `normalize_url` and must exist as a `doc_id` in chunks.jsonl.
- qid prefix = member name, e.g. `A-001`. Each member's part is `data/eval/eval_part_<name>.jsonl`.

**Retriever interface** (`src/retrieval/base.py`):
```python
search(query: str, k: int) -> list[tuple[str, float]]   # (chunk_id, score), best first
```
- Build retrievers with `src.retrieval.build_retriever(name, chunks)`.
  Names: `bm25`, `dense`, `hybrid`, `hybrid_rerank`.
- Scores are comparable only within one retriever.

**Generation output** (`src/rag/generate.py: answer`):
`{question, answer, citations[chunk_id], insufficient, retrieved[(chunk_id, score)], raw}`.
- Citations appear inline as `[chunk_id]`.
- When the context has no answer, the model replies with the marker `INSUFFICIENT_EVIDENCE`.

**Verification output** (`src/rag/verify.py: verify_answer`) adds:
`abstained, abstain_reason, sentences[{text, citations, entail, supported}], verified_answer, verified_citations`.
- `abstain_reason` is one of `model_insufficient`, `low_score`, `no_supported_sentences`, or `null`.
- When abstaining, `verified_answer` is `verify.ABSTAIN_MESSAGE`.

**Metric rules:**
- A retrieved chunk is a hit if its `url` ∈ `gold_urls` (page-level relevance).
- Recall@5 and MRR are computed over answerable questions only.
- Out-of-scope questions are used for abstention metrics.
- Abstention thresholds are tuned per retriever on the dev split: qids whose
  `int(sha1(qid), 16) % 10 < 3`. Results are reported on the rest.

## Directory structure

```
CLAUDE.md  README.md  TASKS.md  requirements.txt  pytest.ini  .env.example  .gitignore
docs/                      proposal.docx, report drafts
src/common/                io.py (jsonl, default paths), schema.py (contract validators),
                           urls.py (normalize_url), seed.py (set_seed)
src/data/                  clean.py, build_corpus.py, check_qa_alignment.py,
                           make_eval_candidates.py, merge_eval.py
src/retrieval/             base.py, __init__.py (build_retriever), bm25.py, dense.py, hybrid.py, rerank.py
src/rag/                   llm.py, cache.py, generate.py, verify.py
src/eval/                  eval_retrieval.py, eval_answers.py
app/streamlit_app.py
tests/                     pytest on data/sample (conftest: mock_llm, FakeRetriever, todo marker)
data/raw/, data/processed/ gitignored (rebuilt by build_corpus.py; FAISS index in data/processed/index/)
data/sample/               5-row fake chunks.jsonl and eval_set.jsonl (versioned)
data/eval/                 eval_part_<name>.jsonl, eval_set.jsonl (versioned)
results/                   experiment CSV/JSONL; results/figures/ for plots
.cache/llm/                LLM response cache (gitignored)
```

## Working conventions

- Default data paths point to `data/sample/`. Switch with `--chunks` / `--eval` or with
  `CHUNKS_PATH` / `EVAL_PATH` in `.env`.
- Unimplemented functions raise `NotImplementedError`. Their tests carry
  `@todo("<owner>", ...)` (an xfail marker). Remove the marker when you implement the function.
- Run `pytest` before every PR. Slow tests that download models run with `pytest -m slow`.
- Work is ordered by dependencies, not by days (see TASKS.md, steps A1…, B1…, C1… and handoffs ①–④).
- Workflow: one branch per person, small PRs into `main`, pull `main` before each work session, push at the end of each session.
