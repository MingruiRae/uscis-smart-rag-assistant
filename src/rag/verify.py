"""Evidence verification and abstention.  Owner: [C]

Checks applied to a ``generate.answer()`` result, in order:
  0. Model refusal: if the generator said INSUFFICIENT_EVIDENCE, abstain.
  1. Retrieval-score threshold: abstain if the top-1 retrieval score is below
     ``threshold``. Scores differ per retriever, so one threshold per retriever
     is tuned on the dev split (``is_dev``) and stored in results/thresholds.json.
  2. Sentence-level NLI: split the answer into sentences; a sentence is
     supported if some 1- or 2-sentence window of its cited chunks (all
     retrieved chunks if it cites none) entails it according to
     ``cross-encoder/nli-deberta-v3-small``.
     Unsupported sentences are removed; if none survive, abstain.

Usage:
    # tune thresholds by running the retrievers on the dev split
    python -m src.rag.verify --tune --retrievers bm25 dense hybrid \
        --chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl
    # or reuse B's retrieval runs (needs fields qid, answerable, top1_score[, method])
    python -m src.rag.verify --tune --runs results/retrieval_main_runs.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Callable

from src.common.io import DEFAULT_CHUNKS, DEFAULT_EVAL, RESULTS_DIR, read_jsonl
from src.rag.generate import CITATION_RE, clean_citations, extract_citations

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_ENTAIL_THRESHOLD = 0.5
THRESHOLDS_PATH = RESULTS_DIR / "thresholds.json"
ABSTAIN_MESSAGE = (
    "I could not find enough evidence in the USCIS pages to answer this reliably. "
    "Please check uscis.gov or consult an immigration attorney."
)

NliFn = Callable[[list[str], str], list[float]]


# --------------------------------------------------------------------------- split
def is_dev(qid: str) -> bool:
    """Deterministic dev split (~30%): int(sha1(qid), 16) % 10 < 3 (see CLAUDE.md)."""
    return int(hashlib.sha1(qid.encode("utf-8")).hexdigest(), 16) % 10 < 3


# ----------------------------------------------------------------------- threshold
def should_abstain(hits: list[tuple[str, float]], threshold: float | None) -> bool:
    """True if there are no hits or the top-1 score is below ``threshold``.

    ``threshold=None`` disables the score check (only empty results abstain).
    """
    if not hits:
        return True
    return threshold is not None and hits[0][1] < threshold


def tune_threshold(top_scores: list[float], answerable: list[bool]) -> float:
    """Threshold that maximizes balanced accuracy of answer/abstain decisions.

    Decision: answer iff score >= threshold. Candidates are midpoints between
    consecutive distinct scores (plus one below the minimum = never abstain).
    Ties go to the lowest threshold (fewest refusals). If one class is missing,
    returns the "never abstain" threshold.
    """
    if not top_scores:
        raise ValueError("no scores to tune on")
    if len(top_scores) != len(answerable):
        raise ValueError("top_scores and answerable must have the same length")
    lo = min(top_scores)
    never = lo - 1.0
    pos = [s for s, a in zip(top_scores, answerable) if a]
    neg = [s for s, a in zip(top_scores, answerable) if not a]
    if not pos or not neg:
        return never
    uniq = sorted(set(top_scores))
    candidates = [never] + [(a + b) / 2 for a, b in zip(uniq, uniq[1:])] + [uniq[-1]]
    best_t, best_acc = never, -1.0
    for t in candidates:
        tpr = sum(s >= t for s in pos) / len(pos)
        tnr = sum(s < t for s in neg) / len(neg)
        acc = (tpr + tnr) / 2
        if acc > best_acc + 1e-12:
            best_t, best_acc = t, acc
    return best_t


# ----------------------------------------------------------------------- sentences
_ABBREVIATIONS = ("U.S.", "e.g.", "i.e.", "etc.", "Mr.", "Mrs.", "Ms.", "Dr.", "No.", "vs.", "Inc.", "Jr.")
_DOT = "․"  # placeholder for protected dots
_BOUNDARY_RE = re.compile(r"([.!?])((?:\s*\[[^\[\]\n]+\])*)\s+(?=\S)")


def split_sentences(text: str) -> list[str]:
    """Split an answer into sentences, keeping inline [chunk_id] citations attached.

    Handles citations placed before ("... I-485 [c1].") or after ("... I-485. [c1]")
    the period, newline-separated list items, and common abbreviations (U.S., e.g.).
    """
    if not text or not text.strip():
        return []
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = protected.replace(abbr, abbr.replace(".", _DOT))
    protected = _BOUNDARY_RE.sub(lambda m: m.group(1) + m.group(2) + "\n", protected)
    parts = [p.strip().lstrip("-*• ").strip() for p in protected.split("\n")]
    return [p.replace(_DOT, ".") for p in parts if p and CITATION_RE.sub("", p).strip(" .")]


def premise_windows(text: str, sizes: tuple[int, ...] = (1, 2)) -> list[str]:
    """Split a chunk into windows of 1 and 2 consecutive sentences.

    Small NLI models score a short claim poorly against a whole multi-sentence
    chunk (a near-verbatim claim scored 0.11 vs. 0.99 against its own sentence),
    so each claim is checked against every window and the max is taken.
    """
    sents = split_sentences(text) or [text]
    windows = []
    for size in sizes:
        for i in range(max(1, len(sents) - size + 1)):
            w = " ".join(sents[i : i + size])
            if w not in windows:
                windows.append(w)
    return windows


def strip_citations(sentence: str) -> str:
    """Sentence text without [..] citation groups (used as the NLI hypothesis)."""
    return re.sub(r"\s+([.,;:!?])", r"\1", CITATION_RE.sub("", sentence)).strip()


# ----------------------------------------------------------------------------- NLI
_models: dict[str, object] = {}


def _load_nli(model_name: str):
    if model_name not in _models:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(model_name, device="cpu")
        labels = {v.lower(): int(k) for k, v in model.model.config.id2label.items()}
        if "entailment" not in labels:
            raise ValueError(f"{model_name} has no 'entailment' label: {labels}")
        _models[model_name] = (model, labels["entailment"])
    return _models[model_name]


def entailment_scores(premises: list[str], hypothesis: str, model_name: str = DEFAULT_NLI_MODEL) -> list[float]:
    """P(entailment) of ``hypothesis`` given each premise (lazy-loaded CrossEncoder).

    The entailment column is looked up from the model's id2label, so label order
    does not matter (nli-deberta-v3-small: contradiction / entailment / neutral).
    """
    if not premises:
        return []
    model, idx = _load_nli(model_name)
    probs = model.predict([(p, hypothesis) for p in premises], apply_softmax=True, show_progress_bar=False)
    return [float(row[idx]) for row in probs]


# -------------------------------------------------------------------------- verify
def verify_answer(
    result: dict,
    lookup: dict[str, dict],
    threshold: float | None,
    entail_threshold: float = DEFAULT_ENTAIL_THRESHOLD,
    nli_fn: NliFn | None = None,
) -> dict:
    """Return a copy of ``result`` with added keys:
        abstained (bool),
        abstain_reason ("model_insufficient" | "low_score" | "no_supported_sentences" | None),
        sentences: [{"text", "citations", "entail", "supported"}],
        verified_answer (str)

    ``nli_fn(premises, hypothesis) -> [p_entail]`` defaults to :func:`entailment_scores`
    (inject a fake in tests). ``threshold=None`` skips the score check.
    """
    nli_fn = nli_fn or entailment_scores
    out = dict(result)
    hits = result.get("retrieved", [])
    retrieved_ids = [cid for cid, _ in hits]
    allowed = set(retrieved_ids)

    reason = None
    if result.get("insufficient"):
        reason = "model_insufficient"
    elif should_abstain(hits, threshold):
        reason = "low_score"

    sentences: list[dict] = []
    if reason is None:
        for sent in split_sentences(result.get("answer", "")):
            cits = extract_citations(sent, allowed)
            premise_ids = cits or retrieved_ids
            premises = [w for cid in premise_ids if cid in lookup for w in premise_windows(lookup[cid]["text"])]
            scores = nli_fn(premises, strip_citations(sent)) if premises else []
            entail = max(scores) if scores else 0.0
            sentences.append(
                {"text": sent, "citations": cits, "entail": entail, "supported": entail >= entail_threshold}
            )
        if not any(s["supported"] for s in sentences):
            reason = "no_supported_sentences"

    out["sentences"] = sentences
    out["abstained"] = reason is not None
    out["abstain_reason"] = reason
    if reason is None:
        kept = " ".join(s["text"] for s in sentences if s["supported"])
        out["verified_answer"] = clean_citations(kept, allowed)
        out["verified_citations"] = extract_citations(kept, allowed)
    else:
        out["verified_answer"] = ABSTAIN_MESSAGE
        out["verified_citations"] = []
    return out


# ---------------------------------------------------------------------- thresholds
def load_thresholds(path: str | Path = THRESHOLDS_PATH) -> dict[str, float]:
    """Read results/thresholds.json ({retriever_name: threshold}); {} if missing."""
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_thresholds(thresholds: dict[str, float], path: str | Path = THRESHOLDS_PATH) -> None:
    """Merge ``thresholds`` into the JSON file (other retrievers' values are kept)."""
    merged = {**load_thresholds(path), **thresholds}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")


def dev_top1_scores_from_retriever(retriever, eval_items: list[dict]) -> tuple[list[float], list[bool]]:
    """Run ``retriever`` on dev-split questions; return (top1 scores, answerable flags)."""
    scores, labels = [], []
    for item in eval_items:
        if not is_dev(item["qid"]):
            continue
        hits = retriever.search(item["question"], 1)
        scores.append(hits[0][1] if hits else -math.inf)
        labels.append(bool(item["answerable"]))
    return scores, labels


def dev_top1_scores_from_runs(rows: list[dict]) -> dict[str, tuple[list[float], list[bool]]]:
    """Group retrieval run rows (qid, answerable, top1_score[, method]) by method, dev split only."""
    grouped: dict[str, tuple[list[float], list[bool]]] = {}
    for r in rows:
        if not is_dev(r["qid"]) or r.get("top1_score") is None:
            continue
        s, a = grouped.setdefault(r.get("method", "default"), ([], []))
        s.append(float(r["top1_score"]))
        a.append(bool(r["answerable"]))
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune per-retriever abstention thresholds on the dev split.")
    parser.add_argument("--tune", action="store_true", help="tune and save thresholds")
    parser.add_argument("--retrievers", nargs="+", default=["hybrid"])
    parser.add_argument("--runs", default=None, help="reuse B's retrieval runs JSONL instead of searching")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--out", default=str(THRESHOLDS_PATH))
    args = parser.parse_args()
    if not args.tune:
        print(json.dumps(load_thresholds(args.out), indent=2))
        return

    if args.runs:
        grouped = dev_top1_scores_from_runs(read_jsonl(args.runs))
    else:
        from src.common.io import load_chunks
        from src.retrieval import build_retriever

        chunks, items = load_chunks(args.chunks), read_jsonl(args.eval)
        grouped = {name: dev_top1_scores_from_retriever(build_retriever(name, chunks), items) for name in args.retrievers}

    tuned = {}
    for name, (scores, labels) in grouped.items():
        n_pos, n_neg = sum(labels), len(labels) - sum(labels)
        if not scores:
            print(f"[verify] {name}: no dev questions, skipped")
            continue
        if not n_pos or not n_neg:
            print(f"[verify] WARNING {name}: dev split needs both answerable and out_of_scope questions")
        tuned[name] = tune_threshold(scores, labels)
        print(f"[verify] {name}: threshold={tuned[name]:.4f}  (dev n={len(scores)}, answerable={n_pos}, oos={n_neg})")
    save_thresholds(tuned, args.out)
    print(f"[verify] saved to {args.out}")


if __name__ == "__main__":
    main()
