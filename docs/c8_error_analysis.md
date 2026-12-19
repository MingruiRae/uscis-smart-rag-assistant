# C8: Answer quality and error analysis

Source: `results/answers_main_*` (test split, 59 questions: 48 answerable and 11 out_of_scope;
generator gemini-3.8-flash (Gemini API, paid tier); NLI `cross-encoder/nli-deberta-v3-small`).
Tables are produced by `python -m src.eval.analyze_answers --tag main`:

- `results/answers_analysis_main_by_qtype.csv`
- `results/answers_analysis_main_abstain.csv`
- `results/answers_analysis_main_cases.jsonl`
- `results/figures/answers_analysis_main_abstain.png`

The per-q_type cells are small (cross_form n=9, exact n=17, paraphrase n=22, out_of_scope n=11).
At these sizes one question moves a cell by 5 to 11 points, so differences of that size are noise.

## 1. Headline: verify vs. no verify

| retriever | condition | OOS abstained ↑ | answerable abstained ↓ | citation acc. | NLI faithfulness | judge |
|---|---|---|---|---|---|---|
| bm25 | no_verify | 1.00 | 0.27 | 0.57 | 0.80 | 1.00 |
| bm25 | verify | 1.00 | 0.40 | 0.60 | 1.00 | 1.00 |
| dense | no_verify | 0.91 | 0.25 | 0.57 | 0.73 | 1.00 |
| dense | verify | 1.00 | 0.42 | 0.60 | 1.00 | 1.00 |
| hybrid | no_verify | 0.91 | 0.21 | 0.55 | 0.76 | 1.00 |
| hybrid | verify | 1.00 | 0.31 | 0.52 | 1.00 | 1.00 |
| hybrid_rerank | no_verify | 1.00 | 0.19 | 0.59 | 0.73 | 0.99 |
| hybrid_rerank | verify | 1.00 | 0.58 | 0.71 | 1.00 | 1.00 |

- **Verification closes the only out-of-scope leak.** Without verification, dense and hybrid each
  answered one out-of-scope question (B-034, below). With verification, every retriever
  abstains on 11/11 out-of-scope questions.
- **The cost is 10 to 40 points more abstention on answerable questions.** Hybrid pays the least
  (+10 points); hybrid_rerank pays the most (+40 points).
- **NLI faithfulness under verify is 1.00 by construction.** The verify step keeps only
  NLI-supported sentences, so this number is not evidence of anything. Compare the no_verify
  NLI score (0.73 to 0.80) with the judge score instead.
- **The LLM judge is not discriminative here.** It gives 5/5 to almost every answer, including
  ones where NLI finds no support. As a sanity check, a deliberately fabricated answer
  ("$5,000 expedite fee, mandatory interview in Washington, D.C.") scored 1/5. So the judge
  catches outright fabrication but not partial or subtle unsupported claims.

## 2. Why answerable questions are refused

![abstention breakdown](../results/figures/answers_analysis_main_abstain.png)

Answerable questions abstained under verify (out of 48), split by whether a gold page was in
the top 5:

| retriever | gold missed: model said insufficient | gold missed: low score | gold retrieved: model said insufficient | gold retrieved: low score | gold retrieved: NLI rejected all |
|---|---|---|---|---|---|
| bm25 | 8 | 2 | 5 | 2 | 2 |
| dense | 11 | 2 | 1 | 3 | 3 |
| hybrid | 9 | 0 | 1 | 4 | 1 |
| hybrid_rerank | 5 | 7 | 4 | 9 | 3 |

1. **Most refusals are retrieval failures, not over-strict verification.** For bm25, dense and
   hybrid, 10 to 13 of the 15 to 20 refusals happen when no gold page is in the top 5. Refusing
   is then the correct behaviour: the generator follows the "answer only from context"
   instruction and outputs `INSUFFICIENT_EVIDENCE`. Better retrieval, not looser verification,
   is the lever for these questions.
2. **hybrid_rerank's score threshold is too strict.** 16 answerable questions fall below
   its threshold (5.46), and 9 of them had a gold page in the top 5. The threshold was tuned on
   the dev split, which holds only 4 out-of-scope questions. Any threshold above the highest
   out-of-scope score gets perfect out-of-scope recall on dev, so the tuning has almost no
   signal from the negative side. The cross-encoder's score range is also wider than the other
   retrievers', which makes a misplaced cut costly. This is a limitation of the dev split
   size, not of reranking itself: without verify, hybrid_rerank has the lowest answerable
   abstention (0.19).
3. **Cross-form questions are the hardest.** Even without verify, 33 to 67% of cross_form
   questions are refused, against 0 to 6% for exact questions. These questions need
   evidence about both I-485 and I-765, which often sits on different pages, so the top 5
   rarely holds all of it.

## 3. Error cases

### 3.1 Missed abstention (out-of-scope question answered), no_verify only

**B-034 (dense, hybrid): "How long is USCIS currently taking to process work permit
applications?"** The answer cites a USCIS news release: "reduced by half EAD processing times
... from FY2021 to date". That is a dated statistic presented as current, which is exactly the
time-sensitive content the system should refuse. Without verify, the generator has no threshold
check, and it treated the news release as evidence. With verify, the top-1 retrieval score for
dense and hybrid was below the tuned threshold (abstain_reason `low_score`), so the system
refused. Here the score threshold is what makes the system abstain.

### 3.2 Hallucination flags are mostly NLI false negatives

The rule "no_verify answer with NLI faithfulness < 0.5" flags 24 answers (14 distinct
questions). Spot checks against the source chunks show that several flagged answers are
correct and almost verbatim. The NLI fails because of how the premise is split into sentences:

- **B-021**: "Failure to submit a requested original document may result in denial or
  revocation of the underlying application or benefit." This matches the chunk almost word
  for word. The chunk text reads `...or benefit.[19]An officer may check...`: the footnote
  marker glues two sentences together, so no premise window contains the sentence alone.
  Max P(entail) = 0.18; with the clean sentence as the premise, 0.98.
- **A-008**: "the principal applicant must not have filed ... (Form I-485)". In the source
  this is a bullet item ("The principal applicant has not filed ... Form I-485;") under the
  header "to be eligible for an EAD based on compelling circumstances, the applicant must
  meet...". The item without its header does not entail the claim (0.01 to 0.40); header plus
  item does (0.99).
- **B-013**: the evidence is in a tab-separated table (Issue / Positive Factors / Negative
  Factors). Sentence splitting breaks the table rows apart, so the NLI never sees the row.

The judge scored all three 5/5. The same false negatives cause the "gold retrieved, NLI
rejected all" refusals in Section 2 (A-008, B-013 and B-021 checked by hand; A-023 also looks like one): under verify, those correct
answers were replaced with the abstain message.

**Implication.** The NLI check is precise on fabricated claims, but it under-supports correct
claims whose evidence is in footnoted, bulleted or tabular text. The policy manual uses these
formats heavily. A fix would remove footnote markers and attach list headers to their items
when building premise windows (`verify.premise_windows`). It can be evaluated on the saved
answers with no new API calls.

### 3.3 Citation error (gold page retrieved, cited chunk not from it)

**A-023 (bm25, hybrid, hybrid_rerank): "Does the Child Status Protection Act cover ... people
adjusting status inside the U.S.?"** The answer is correct, but it cites a CSPA page that is not
the gold page. Several USCIS pages state the same rule. The page-level hit rule counts this as
a citation error, so citation accuracy underestimates correctness when the same rule appears
on multiple pages.

**C-049 (dense): I-765 + I-131 while I-485 is pending.** The answer is correct, but the cited
chunk comes from a different green-card page than the gold page, for the same reason.

### 3.4 Generator noise

**A-002** (seen in a trial run before the final Gemini runs): the generator wrote "USC IS" with
a narrow no-break space (U+202F) inside "USCIS". That single token dropped P(entail) from 0.996
to 0.089, and the answer was refused. That trial output also contained non-breaking hyphens
("I‑485", U+2011). The final gemini-3.8-flash answers in `results/answers_main_*` contain neither
character, so this does not affect the results above. Text normalisation before NLI is still
worth adding in case a different model is used. It has been implemented on a local branch,
but the results above do not include it.

## 4. Takeaways for the report

1. Verification reliably blocks out-of-scope answers (11/11 for every retriever). Its cost in
   answer coverage is mostly inherited from retrieval misses, not caused by the verifier.
2. Most refusals of answerable questions happen when no gold page is in the top 5. A gold page
   appears in the top 5 for 26/48 (dense), 29/48 (bm25, hybrid) and 33/48 (hybrid_rerank)
   answerable questions. hybrid_rerank retrieves the gold page most often, but its threshold
   then refuses 16 answerable questions, which cancels that advantage.
3. The abstention threshold needs more negative examples than 4. hybrid_rerank shows how a
   poorly constrained threshold can erase a retriever's advantage.
4. NLI faithfulness and the LLM judge disagree. The judge misses subtle unsupported claims;
   the NLI rejects correct claims drawn from footnotes, lists and tables. Neither alone is a
   reliable faithfulness metric; report both, together with the spot checks above.
