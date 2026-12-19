"""Answer-quality evaluation, with vs. without the verification module.  Owner: [C]

For every question: retrieve top-k -> generate (cached LLM call) -> verify.
Two conditions are compared on the same generated answers:
  * no_verify -- the raw generated answer; abstains only if the model itself
                 replied INSUFFICIENT_EVIDENCE
  * verify    -- verify.verify_answer: model refusal + retrieval-score threshold
                 + sentence-level NLI filtering

Metrics (overall "ALL" and per q_type, per condition):
  * abstain_rate, abstain_out_of_scope (want high), abstain_answerable (want low)
  * citation_accuracy  -- share of cited chunk_ids whose url is in gold_urls
                          (answered, answerable questions only)
  * faithfulness_nli   -- share of answer sentences entailed by their cited chunks.
                          NOTE: in the verify condition this is 1.0 by construction
                          (unsupported sentences were removed), so it is only an
                          independent measurement for no_verify.
  * faithfulness_judge -- optional (--judge) LLM-as-judge score in [0, 1]; the
                          independent faithfulness comparison between conditions.

Every LLM call goes through llm.generate and is cached, so re-runs are free and an
interrupted run (e.g. quota exhausted) resumes where it stopped.

Outputs (results/):
    answers_<tag>_<retriever>_runs.jsonl     one row per (question, condition)
    answers_<tag>_<retriever>_metrics.csv    rows: (condition, q_type, metrics)
    answers_<tag>_<retriever>_config.json    args + threshold + LLM settings used

Usage:
    python -m src.eval.eval_answers --retriever hybrid --chunks data/processed/chunks.jsonl \
        --eval data/eval/eval_set.jsonl --tag main --limit 5      # smoke test first
    python -m src.eval.eval_answers --retriever hybrid --tag main --judge
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
from pathlib import Path

from src.common.io import DEFAULT_CHUNKS, DEFAULT_EVAL, RESULTS_DIR, chunk_lookup, load_chunks, read_jsonl, write_jsonl
from src.common.seed import DEFAULT_SEED, set_seed
from src.rag import generate, llm, verify

CONDITIONS = ("no_verify", "verify")


def llm_settings() -> dict:
    """Provider, model and sampling params that llm.generate uses in this run.

    Generation and the judge both call llm.generate with its default temperature
    and max_tokens, so those defaults are read from its signature. Provider and
    model come from the same .env resolution llm.generate uses.
    """
    try:
        cfg = llm._config()
        provider, model = cfg.provider, cfg.model
    except Exception:  # bad LLM_PROVIDER etc.; the run itself would already have failed
        provider = model = None
    try:
        params = inspect.signature(llm.generate).parameters
    except (TypeError, ValueError):
        params = {}

    def default(name: str):
        p = params.get(name)
        return None if p is None or p.default is inspect.Parameter.empty else p.default

    return {
        "llm_provider": provider,
        "llm_model": model,
        "temperature": default("temperature"),
        "max_tokens": default("max_tokens"),
    }


# ------------------------------------------------------------------------ metrics
def citation_accuracy(citations: list[str], lookup: dict[str, dict], gold_urls: list[str]) -> float | None:
    """Fraction of citations whose chunk url is a gold url; None if nothing was cited."""
    if not citations:
        return None
    gold = set(gold_urls)
    return sum(lookup.get(c, {}).get("url") in gold for c in citations) / len(citations)


def faithfulness(sentences: list[dict]) -> float | None:
    """Fraction of sentences marked supported (from verify_answer); None if no sentences."""
    if not sentences:
        return None
    return sum(bool(s["supported"]) for s in sentences) / len(sentences)


def _mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def abstention_rates(rows: list[dict]) -> dict[str, float | None]:
    """{"abstain_out_of_scope": ..., "abstain_answerable": ...} from per-question rows.

    A rate is None when the group has no questions of that kind.
    """
    return {
        "abstain_out_of_scope": _mean(float(r["abstained"]) for r in rows if not r["answerable"]),
        "abstain_answerable": _mean(float(r["abstained"]) for r in rows if r["answerable"]),
    }


# -------------------------------------------------------------------------- judge
def judge_prompt(question: str, answer: str, context: list[dict]) -> str:
    """LLM-as-judge prompt returning a 1-5 faithfulness score as JSON."""
    ctx = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in context)
    return f"""You are grading whether an answer is faithful to the given context passages.
Faithful means every claim in the answer is directly supported by the context. Do not use
outside knowledge and do not grade helpfulness or style.

Score from 1 to 5:
5 = every claim is supported by the context
4 = almost all supported; one minor unsupported detail
3 = some claims supported, some not
2 = mostly unsupported
1 = contradicts the context or is entirely unsupported

Context:
{ctx}

Question: {question}

Answer:
{answer}

Return ONLY JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""


def parse_judge(raw: str) -> float | None:
    """Map the judge's 1-5 score to [0, 1]; None if it cannot be parsed."""
    m = re.search(r'"score"\s*:\s*([1-5])', raw or "") or re.search(r"\b([1-5])\b", raw or "")
    return None if not m else (int(m.group(1)) - 1) / 4


def judge(question: str, answer: str, context: list[dict]) -> float | None:
    return parse_judge(llm.generate(judge_prompt(question, answer, context)))


# --------------------------------------------------------------------- evaluation
def _memo_nli(nli_fn):
    cache: dict[tuple, list[float]] = {}

    def wrapped(premises: list[str], hypothesis: str) -> list[float]:
        key = (tuple(premises), hypothesis)
        if key not in cache:
            cache[key] = nli_fn(premises, hypothesis)
        return cache[key]

    return wrapped


def evaluate_item(item: dict, retriever, lookup: dict[str, dict], threshold: float | None,
                  k: int, use_judge: bool, nli_fn) -> list[dict]:
    """Generate once, then score the no_verify and verify conditions. Returns 2 rows."""
    res = generate.answer(item["question"], retriever, lookup, k)
    context = [lookup[cid] for cid, _ in res["retrieved"] if cid in lookup]
    # threshold=None -> sentence NLI on the full raw answer (measurement for no_verify)
    measured = verify.verify_answer(res, lookup, None, nli_fn=nli_fn)
    verified = verify.verify_answer(res, lookup, threshold, nli_fn=nli_fn)

    base = {"qid": item["qid"], "q_type": item["q_type"], "answerable": item["answerable"],
            "question": item["question"], "retrieved": res["retrieved"]}
    rows = []
    for cond in CONDITIONS:
        if cond == "no_verify":
            abstained = bool(res["insufficient"])
            reason = "model_insufficient" if abstained else None
            answer, cits, sents = res["answer"], res["citations"], measured["sentences"]
        else:
            abstained, reason = verified["abstained"], verified["abstain_reason"]
            answer, cits = verified["verified_answer"], verified["verified_citations"]
            sents = [s for s in verified["sentences"] if s["supported"]]
        row = {**base, "condition": cond, "abstained": abstained, "abstain_reason": reason,
               "answer": answer, "citations": cits,
               "citation_accuracy": None, "faithfulness_nli": None, "faithfulness_judge": None}
        if not abstained:
            if item["answerable"]:
                row["citation_accuracy"] = citation_accuracy(cits, lookup, item["gold_urls"])
            row["faithfulness_nli"] = faithfulness(sents)
            if use_judge:
                row["faithfulness_judge"] = judge(item["question"], answer, context)
        rows.append(row)
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    """Metrics per (condition, q_type) plus (condition, "ALL")."""
    out = []
    for cond in CONDITIONS:
        cond_rows = [r for r in rows if r["condition"] == cond]
        groups = {"ALL": cond_rows}
        for r in cond_rows:
            groups.setdefault(r["q_type"], []).append(r)
        for q_type, g in groups.items():
            answered = [r for r in g if not r["abstained"]]
            out.append({
                "condition": cond,
                "q_type": q_type,
                "n": len(g),
                "abstain_rate": _mean(float(r["abstained"]) for r in g),
                **abstention_rates(g),
                "citation_accuracy": _mean(r["citation_accuracy"] for r in answered),
                "faithfulness_nli": _mean(r["faithfulness_nli"] for r in answered),
                "faithfulness_judge": _mean(r["faithfulness_judge"] for r in answered),
            })
    return out


def select_split(items: list[dict], split: str) -> list[dict]:
    if split == "all":
        return items
    want_dev = split == "dev"
    return [i for i in items if verify.is_dev(i["qid"]) == want_dev]


def main() -> None:
    import pandas as pd

    from src.retrieval import METHODS, build_retriever

    parser = argparse.ArgumentParser(description="Evaluate RAG answers with/without verification.")
    parser.add_argument("--retriever", choices=METHODS, default="hybrid")
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--threshold-file", default=str(verify.THRESHOLDS_PATH))
    parser.add_argument("--threshold", type=float, default=None, help="override the tuned threshold")
    parser.add_argument("--split", choices=["test", "dev", "all"], default="test",
                        help="report on the test split (non-dev) by default")
    parser.add_argument("--k", type=int, default=generate.TOP_K)
    parser.add_argument("--judge", action="store_true", help="also run LLM-as-judge (extra API calls)")
    parser.add_argument("--limit", type=int, default=None, help="only first N questions (debug)")
    parser.add_argument("--tag", default="main")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    set_seed(args.seed)

    chunks = load_chunks(args.chunks)
    lookup = chunk_lookup(chunks)
    items = select_split(read_jsonl(args.eval), args.split)[: args.limit]
    threshold = args.threshold
    if threshold is None:
        threshold = verify.load_thresholds(args.threshold_file).get(args.retriever)
        if threshold is None:
            print(f"[answers] WARNING: no tuned threshold for '{args.retriever}' - score check disabled. "
                  f"Run: python -m src.rag.verify --tune --retrievers {args.retriever}")
    retriever = build_retriever(args.retriever, chunks)
    nli_fn = _memo_nli(verify.entailment_scores)

    rows: list[dict] = []
    for n, item in enumerate(items, 1):
        rows.extend(evaluate_item(item, retriever, lookup, threshold, args.k, args.judge, nli_fn))
        print(f"[answers] {n}/{len(items)} {item['qid']}")

    out_dir = Path(args.out_dir)
    prefix = f"answers_{args.tag}_{args.retriever}"
    write_jsonl(rows, out_dir / f"{prefix}_runs.jsonl")
    metrics = pd.DataFrame(aggregate(rows))
    metrics.insert(0, "retriever", args.retriever)
    metrics.insert(1, "threshold", threshold)
    metrics.to_csv(out_dir / f"{prefix}_metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics[metrics["q_type"] == "ALL"].round(3).to_string(index=False))
    meta = {"args": vars(args), "threshold": threshold, "n_questions": len(items), **llm_settings()}
    (out_dir / f"{prefix}_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[answers] wrote {out_dir / prefix}_*.{{jsonl,csv,json}}")


if __name__ == "__main__":
    main()
