"""Error analysis of the answer experiment (C8).  Owner: [C]

Reads the saved runs from eval_answers.py (no API calls, no retrieval) and writes:

    results/answers_analysis_<tag>_by_qtype.csv   metrics per (retriever, condition, q_type)
    results/answers_analysis_<tag>_abstain.csv    answerable questions abstained under
                                                  "verify", by reason x whether a gold page
                                                  was in the top-k
    results/answers_analysis_<tag>_cases.jsonl    error-case candidates (see CATEGORIES)
    results/figures/answers_analysis_<tag>_abstain.png

Error categories (all rules are deterministic, so the case list is reproducible):
    hallucination      no_verify answer with NLI faithfulness < 0.5 (most sentences
                       not entailed by the cited chunks)
    citation_error     answered, answerable, a gold page WAS retrieved, but none of the
                       cited chunks is on a gold page (citation_accuracy == 0)
    over_abstention    answerable, abstained under verify although a gold page was
                       retrieved (the retrieval did its job; generation/verify refused)
    missed_abstention  out_of_scope question answered (not abstained)

Usage:
    python -m src.eval.analyze_answers --chunks data/processed/chunks.jsonl \
        --eval data/eval/eval_set.jsonl --tag main
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.common.io import DEFAULT_CHUNKS, DEFAULT_EVAL, RESULTS_DIR, load_chunks, read_jsonl, write_jsonl

RETRIEVERS = ("bm25", "dense", "hybrid", "hybrid_rerank")
CATEGORIES = ("hallucination", "citation_error", "over_abstention", "missed_abstention")
HALLUCINATION_MAX_NLI = 0.5

# Stacked-bar segments for the abstention figure: (key, label, colour).
# Retrieval misses in greys (not the generator's fault), gold-retrieved in warm tones.
ABSTAIN_SEGMENTS = (
    ("miss/model_insufficient", "gold missed -> model said insufficient", "#9e9e9e"),
    ("miss/low_score", "gold missed -> low retrieval score", "#cfcfcf"),
    ("hit/model_insufficient", "gold retrieved -> model said insufficient", "#ec4647"),
    ("hit/low_score", "gold retrieved -> low retrieval score", "#f2a600"),
    ("hit/no_supported_sentences", "gold retrieved -> NLI rejected all sentences", "#6a4ce2"),
)


def gold_retrieved(row: dict, url_of: dict[str, str], gold_urls: set[str]) -> bool:
    """True iff any retrieved chunk is on a gold page (page-level hit rule)."""
    return any(url_of.get(cid) in gold_urls for cid, _ in row["retrieved"])


def abstain_breakdown(rows: list[dict], url_of: dict[str, str], gold: dict[str, set[str]]) -> Counter:
    """Count answerable questions abstained under 'verify' by '<hit|miss>/<reason>'."""
    counts: Counter = Counter()
    for r in rows:
        if r["condition"] == "verify" and r["answerable"] and r["abstained"]:
            hit = "hit" if gold_retrieved(r, url_of, gold[r["qid"]]) else "miss"
            counts[f"{hit}/{r['abstain_reason']}"] += 1
    return counts


def classify_errors(rows: list[dict], url_of: dict[str, str], gold: dict[str, set[str]]) -> list[dict]:
    """Return one record per (category, row) that matches a CATEGORIES rule."""
    cases = []
    for r in rows:
        answered = not r["abstained"]
        hit = r["answerable"] and gold_retrieved(r, url_of, gold[r["qid"]])
        cats = []
        if r["condition"] == "no_verify" and answered and r["faithfulness_nli"] is not None \
                and r["faithfulness_nli"] < HALLUCINATION_MAX_NLI:
            cats.append("hallucination")
        if answered and r["answerable"] and hit and r["citation_accuracy"] == 0:
            cats.append("citation_error")
        if r["condition"] == "verify" and r["answerable"] and r["abstained"] and hit:
            cats.append("over_abstention")
        if not r["answerable"] and answered:
            cats.append("missed_abstention")
        for cat in cats:
            cases.append({
                "category": cat,
                "qid": r["qid"],
                "q_type": r["q_type"],
                "condition": r["condition"],
                "question": r["question"],
                "answer": r["answer"],
                "abstain_reason": r["abstain_reason"],
                "gold_retrieved": hit,
                "citation_accuracy": r["citation_accuracy"],
                "faithfulness_nli": r["faithfulness_nli"],
                "faithfulness_judge": r["faithfulness_judge"],
                "citations": r["citations"],
                "retrieved": r["retrieved"],
            })
    return cases


def plot_abstain(table: list[dict], path: Path) -> Path:
    """Stacked horizontal bars: answerable abstentions under verify, per retriever."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.eval.eval_retrieval import TEXT_PRIMARY, TEXT_SECONDARY, _bar_style

    retrievers = [t["retriever"] for t in table]
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=150)
    left = [0] * len(table)
    for key, label, colour in ABSTAIN_SEGMENTS:
        vals = [t.get(key, 0) for t in table]
        bars = ax.barh(retrievers, vals, left=left, color=colour, edgecolor="white", linewidth=1.0, label=label)
        for b, v in zip(bars, vals):
            if v >= 2:
                ax.annotate(str(v), (b.get_x() + b.get_width() / 2, b.get_y() + b.get_height() / 2),
                            ha="center", va="center", fontsize=7, color=TEXT_PRIMARY)
        left = [a + v for a, v in zip(left, vals)]
    for i, t in enumerate(table):
        ax.annotate(f"{left[i]}/{t['n_answerable']}", (left[i], i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.invert_yaxis()
    ax.set_xlabel("answerable questions abstained (verify condition)", color=TEXT_SECONDARY)
    ax.set_title("Why answerable questions were refused", color=TEXT_PRIMARY, fontsize=11, loc="left")
    _bar_style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.margins(x=0.12)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.25))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description="Error analysis of eval_answers.py runs.")
    parser.add_argument("--retrievers", nargs="+", default=list(RETRIEVERS))
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--runs-tag", default="main", help="tag of the answers_<tag>_<retriever> files to read")
    parser.add_argument("--tag", default="main", help="tag for the analysis outputs")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()

    results = Path(args.results_dir)
    url_of = {c["chunk_id"]: c["url"] for c in load_chunks(args.chunks)}
    gold = {e["qid"]: set(e["gold_urls"]) for e in read_jsonl(args.eval)}

    by_qtype, abstain_table, cases = [], [], []
    for name in args.retrievers:
        prefix = results / f"answers_{args.runs_tag}_{name}"
        rows = read_jsonl(f"{prefix}_runs.jsonl")
        missing = {r["qid"] for r in rows} - set(gold)
        if missing:
            raise SystemExit(f"{name}: qids not in {args.eval}: {sorted(missing)[:5]}")
        by_qtype.append(pd.read_csv(f"{prefix}_metrics.csv"))
        counts = abstain_breakdown(rows, url_of, gold)
        n_ans = sum(1 for r in rows if r["condition"] == "verify" and r["answerable"])
        abstain_table.append({"retriever": name, "n_answerable": n_ans, **counts})
        cases += [{"retriever": name, **c} for c in classify_errors(rows, url_of, gold)]

    out = f"answers_analysis_{args.tag}"
    pd.concat(by_qtype).to_csv(results / f"{out}_by_qtype.csv", index=False)
    cols = ["retriever", "n_answerable"] + [k for k, _, _ in ABSTAIN_SEGMENTS]
    abstain_df = pd.DataFrame(abstain_table).reindex(columns=cols).fillna(0)
    abstain_df[cols[1:]] = abstain_df[cols[1:]].astype(int)
    abstain_df.to_csv(results / f"{out}_abstain.csv", index=False)
    write_jsonl(cases, results / f"{out}_cases.jsonl")
    fig = plot_abstain(abstain_df.to_dict("records"), results / "figures" / f"{out}_abstain.png")

    print(abstain_df.to_string(index=False))
    summary = pd.DataFrame(cases).groupby(["category", "retriever", "condition"]).size() if cases else "no cases"
    print(summary)
    print(f"[analysis] wrote {results / out}_{{by_qtype.csv,abstain.csv,cases.jsonl}} and {fig}")


if __name__ == "__main__":
    main()
