"""Answer-quality evaluation, with vs. without the verification module.  Owner: [C]

Metrics (overall and per q_type):
  * faithfulness       -- share of answer sentences supported by the cited chunks
                          (NLI from verify.py; optionally LLM-as-judge via llm.generate)
  * citation_accuracy  -- share of cited chunk_ids whose url is in gold_urls
                          (answerable questions only)
  * abstention         -- abstain rate on out_of_scope (want high) and on
                          answerable questions (want low = over-refusal)

Every LLM call goes through llm.generate and is cached, so re-runs are free.

Outputs (results/):
    answers_<tag>_runs.jsonl       per-question generation + verification output
    answers_<tag>_metrics.csv      rows: (condition in {no_verify, verify}, q_type, metrics)

Usage:
    python -m src.eval.eval_answers --retriever hybrid --chunks data/processed/chunks.jsonl \
        --eval data/eval/eval_set.jsonl --threshold-file results/thresholds.json --tag main
"""

from __future__ import annotations

import argparse

from src.common.io import DEFAULT_CHUNKS, DEFAULT_EVAL, RESULTS_DIR
from src.common.seed import DEFAULT_SEED


def citation_accuracy(citations: list[str], lookup: dict[str, dict], gold_urls: list[str]) -> float | None:
    """Fraction of citations whose chunk url is a gold url; None if nothing was cited. TODO [C]"""
    raise NotImplementedError


def faithfulness(sentences: list[dict]) -> float | None:
    """Fraction of sentences marked supported (from verify_answer); None if no sentences. TODO [C]"""
    raise NotImplementedError


def abstention_rates(rows: list[dict]) -> dict[str, float]:
    """{"abstain_out_of_scope": ..., "abstain_answerable": ...} from per-question rows. TODO [C]"""
    raise NotImplementedError


def judge_prompt(question: str, answer: str, context: list[dict]) -> str:
    """Optional LLM-as-judge prompt returning a 1-5 faithfulness score as JSON. TODO [C]"""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG answers with/without verification.")
    parser.add_argument("--retriever", default="hybrid")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--threshold-file", default=str(RESULTS_DIR / "thresholds.json"))
    parser.add_argument("--judge", action="store_true", help="also run LLM-as-judge")
    parser.add_argument("--limit", type=int, default=None, help="only first N questions (debug)")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.parse_args()
    raise NotImplementedError("TODO [C]: generate -> verify -> metrics for both conditions")


if __name__ == "__main__":
    main()
