# B9: Retrieval analysis

Source: `results/retrieval_main_*` (81 questions, 66 answerable; page-level relevance; laptop CPU,
`OMP_NUM_THREADS=1`) and `results/retrieval_bge_base_*` (embedding comparison).
Figures: `results/figures/retrieval_main_{recall5,mrr,latency}.png`.

## Overall (Recall@5 and MRR@10 on 66 answerable questions; latency on all 81)

| method | Recall@5 | MRR@10 | mean latency (ms) | p95 (ms) |
|---|---|---|---|---|
| bm25 | 0.652 | 0.477 | 2.3 | 3.2 |
| dense (bge-small) | 0.561 | 0.475 | 9.7 | 13.1 |
| hybrid (RRF, k=60) | 0.636 | 0.540 | 13.7 | 16.4 |
| hybrid + rerank (MiniLM-L6, top 20) | 0.727 | 0.563 | 882 | 1043 |

## By question type

| q_type (n) | metric | bm25 | dense | hybrid | hybrid_rerank |
|---|---|---|---|---|---|
| exact (27) | Recall@5 | 0.889 | 0.741 | 0.852 | 0.926 |
| exact (27) | MRR | 0.683 | 0.637 | 0.746 | 0.793 |
| paraphrase (27) | Recall@5 | 0.444 | 0.444 | 0.444 | 0.556 |
| paraphrase (27) | MRR | 0.268 | 0.378 | 0.382 | 0.362 |
| cross_form (12) | Recall@5 | 0.583 | 0.417 | 0.583 | 0.667 |
| cross_form (12) | MRR | 0.484 | 0.331 | 0.432 | 0.500 |

## Answers to the research question

- **BM25 beats small dense embeddings on this corpus.** USCIS text is full of form numbers and legal
  terms, and the BM25 tokenizer canonicalises form numbers ("I485" → "i-485"). On exact questions
  BM25 reaches 0.89 Recall@5.
- **Dense helps ranking on paraphrases, not coverage.** On paraphrases, dense and BM25 find a gold
  page equally often (0.44), but dense ranks it higher (MRR 0.38 vs. 0.27).
- **RRF improves MRR more than Recall@5.** Hybrid has the best MRR of the fast methods (0.54), but
  its Recall@5 is just below BM25: when dense is weak, fusion promotes some dense misses.
- **Reranking has the highest Recall@5 on every type and the best MRR@10 on exact and cross-form
  questions; on paraphrase questions hybrid (0.382) and dense (0.378) have higher MRR@10 than rerank
  (0.362).** It costs about 65× the hybrid latency (~0.9 s per query on CPU), which is small next to
  LLM generation.

## Failure patterns (per answerable question, which methods hit)

- 32/66: all four methods hit. 14/66: all four miss (10 paraphrase, 2 exact, 2 cross-form).
- 10 questions are hit by BM25 but missed by dense. Most contain exact terms, e.g. A-017 "INA 245(i)
  interview", C-045 "Form I-485 pending".
- 4 questions are hit by dense but missed by BM25. All are lay paraphrases, e.g. B-008 "my child might
  turn 21", C-024 "worked without authorization".
- Typical misses:
  - **Incomplete gold labels.** A-003 "When can you file Form I-485?": every method returns the
    I-485 instructions, which also answer the question, but only the adjustment-of-status page is
    gold. Page-level scoring underestimates retrieval quality in such cases.
  - **Vocabulary gap.** B-016 "challenge the decision to a higher authority" never reaches the
    Policy Manual chapter that uses "appeal" and "motion".
  - **Sibling chapters.** C-011 (approval date): retrieval returns Volume 7 Part F chapters 2, 5,
    8, 9 and 10 instead of chapter 4. These chapters share boilerplate.

## Embedding comparison

| model | method | Recall@5 | MRR@10 | mean latency (ms) |
|---|---|---|---|---|
| bge-small (384-d) | dense | 0.561 | 0.475 | 9.7 |
| bge-base (768-d) | dense | 0.561 | 0.422 | 26.0 |
| bge-small | hybrid | 0.636 | 0.540 | 13.7 |
| bge-base | hybrid | 0.667 | 0.543 | 29.9 |

- **On its own, the larger model does not help.** Dense Recall@5 is unchanged and MRR drops.
- **Fused with BM25, it does.** Hybrid Recall@5 rises to 0.667 and becomes the best fast method,
  above BM25 (0.652). Per type, bge-base hybrid reaches exact 0.85, paraphrase 0.48 and cross_form
  0.67. bge-base appears to make errors that BM25 does not, so the fusion complements better.
- **Cost:** per-query dense latency is about 2.7× higher (26 ms vs. 9.7 ms). That is negligible
  next to generation.
