"""Evidence verification and abstention.  Owner: [C]

Two independent checks applied to a ``generate.answer()`` result:
  1. Retrieval-score threshold: abstain if the top-1 retrieval score is below
     ``threshold``. Scores differ per retriever, so tune one threshold per
     retriever on the validation split (``tune_threshold``) and store it in
     results/thresholds.json.
  2. Sentence-level NLI: split the answer into sentences; each sentence must be
     entailed by at least one of its cited chunks according to
     ``cross-encoder/nli-deberta-v3-small``. Unsupported sentences are removed
     (or the whole answer is withheld if none survive).

Usage:
    python -m src.rag.verify --tune --retriever hybrid --eval data/eval/eval_set.jsonl
"""

from __future__ import annotations

import argparse

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
ABSTAIN_MESSAGE = (
    "I could not find enough evidence in the USCIS pages to answer this reliably. "
    "Please check uscis.gov or consult an immigration attorney."
)


def should_abstain(hits: list[tuple[str, float]], threshold: float) -> bool:
    """True if there are no hits or the top-1 score is below ``threshold``. TODO [C]"""
    raise NotImplementedError


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping inline [chunk_id] citations attached. TODO [C]"""
    raise NotImplementedError


def entailment_scores(premises: list[str], hypothesis: str, model_name: str = DEFAULT_NLI_MODEL) -> list[float]:
    """P(entailment) of ``hypothesis`` given each premise (lazy-loaded CrossEncoder).

    TODO [C]: check the label order of the NLI model (contradiction/entailment/neutral).
    """
    raise NotImplementedError


def verify_answer(
    result: dict,
    lookup: dict[str, dict],
    threshold: float,
    entail_threshold: float = 0.5,
) -> dict:
    """Return a copy of ``result`` with added keys:
        abstained (bool), abstain_reason ("low_score" | "no_supported_sentences" | None),
        sentences: [{"text", "citations", "entail", "supported"}],
        verified_answer (str)
    TODO [C]
    """
    raise NotImplementedError


def tune_threshold(top_scores: list[float], answerable: list[bool]) -> float:
    """Pick the threshold that maximizes balanced accuracy of answer/abstain decisions. TODO [C]"""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune abstention threshold / verify answers.")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--retriever", default="hybrid")
    parser.add_argument("--chunks", default=None)
    parser.add_argument("--eval", default=None)
    parser.parse_args()
    raise NotImplementedError("TODO [C]: wire threshold tuning on the validation split")


if __name__ == "__main__":
    main()
