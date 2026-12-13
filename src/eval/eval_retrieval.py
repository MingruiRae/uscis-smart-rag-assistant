"""Retrieval evaluation: Recall@5, MRR and latency, overall and per q_type.  Owner: [B]

Hit rule: a retrieved chunk is relevant iff its ``url`` is in the question's
``gold_urls`` (page-level relevance). Questions with ``answerable == False``
(out_of_scope) have no gold urls and are excluded from Recall/MRR; they are
still timed and their top-1 scores are saved for threshold tuning in verify.py.

Outputs (results/):
    retrieval_<tag>_overall.csv   one row per method
    retrieval_<tag>_by_qtype.csv  one row per (method, q_type)
    retrieval_<tag>_runs.jsonl    per-question hits, ranks, latency, top-1 score
    figures/retrieval_<tag>_*.png

Usage:
    python -m src.eval.eval_retrieval --methods bm25 dense hybrid hybrid_rerank \
        --chunks data/processed/chunks.jsonl --eval data/eval/eval_set.jsonl --tag main
    python -m src.eval.eval_retrieval --methods dense --model BAAI/bge-base-en-v1.5 --tag bge_base
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.common.io import (
    DEFAULT_CHUNKS,
    DEFAULT_EVAL,
    RESULTS_DIR,
    chunk_lookup,
    load_chunks,
    read_jsonl,
    write_jsonl,
)
from src.common.seed import DEFAULT_SEED, set_seed
from src.retrieval import build_retriever
from src.retrieval.dense import DEFAULT_MODEL as DEFAULT_DENSE_MODEL

K = 5
MRR_DEPTH = 10  # MRR is computed over the top 10 (MRR@10); Recall uses the top K
Q_TYPE_ORDER = ("exact", "paraphrase", "cross_form", "out_of_scope")

# Fixed colour per method (colour follows the method, never its position in a run).
METHOD_COLORS = {
    "bm25": "#257de0",
    "dense": "#f47230",
    "hybrid": "#00b894",
    "hybrid_rerank": "#f2a600",
}
EXTRA_COLORS = ("#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"


def method_color(method: str, methods: list[str]) -> str:
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    extras = [m for m in methods if m not in METHOD_COLORS]
    return EXTRA_COLORS[extras.index(method) % len(EXTRA_COLORS)]


def first_relevant_rank(retrieved_urls: list[str], gold_urls: list[str]) -> int | None:
    """1-based rank of the first retrieved url in gold_urls, or None."""
    gold = set(gold_urls)
    for rank, url in enumerate(retrieved_urls, start=1):
        if url in gold:
            return rank
    return None


def recall_at_k(retrieved_urls: list[str], gold_urls: list[str], k: int = K) -> float:
    """1.0 if any of the top-k retrieved urls is a gold url, else 0.0 (hit-rate style)."""
    rank = first_relevant_rank(retrieved_urls[:k], gold_urls)
    return 1.0 if rank is not None else 0.0


def reciprocal_rank(retrieved_urls: list[str], gold_urls: list[str], k: int | None = None) -> float:
    """1 / rank of the first relevant url (0 if none within the first ``k``, all if k is None)."""
    urls = retrieved_urls if k is None else retrieved_urls[:k]
    rank = first_relevant_rank(urls, gold_urls)
    return 0.0 if rank is None else 1.0 / rank


def evaluate_retriever(
    retriever,
    eval_items: list[dict],
    lookup: dict[str, dict],
    k: int = K,
    mrr_depth: int = MRR_DEPTH,
) -> list[dict]:
    """Run every question; return per-question rows
    {method, qid, q_type, answerable, retrieved, retrieved_urls, first_rank,
     recall, rr, latency_ms, top1_score}.

    * One warm-up query is run first so model loading is not counted as latency.
    * Each search fetches ``max(k, mrr_depth)`` hits and is timed with perf_counter.
    * ``recall`` = Recall@k over the top-k; ``rr`` = reciprocal rank over the top
      ``mrr_depth`` (MRR@10 by default, so a gold page at rank 6-10 still earns credit).
    * Out-of-scope questions (answerable == False) get recall/rr = None but still
      record latency and ``top1_score`` (used by verify.py threshold tuning).
    """
    depth = max(k, mrr_depth)
    method = getattr(retriever, "name", type(retriever).__name__)
    if eval_items:
        retriever.search(eval_items[0]["question"], depth)  # warm-up (loads models / index)

    rows: list[dict] = []
    for item in eval_items:
        t0 = time.perf_counter()
        hits = retriever.search(item["question"], depth)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        urls = [lookup[cid]["url"] for cid, _ in hits]
        answerable = bool(item.get("answerable", True))
        gold = item.get("gold_urls", [])
        if answerable:
            recall = recall_at_k(urls, gold, k)
            rr = reciprocal_rank(urls, gold, mrr_depth)
            first_rank = first_relevant_rank(urls[:mrr_depth], gold)
        else:
            recall = rr = first_rank = None

        rows.append(
            {
                "method": method,
                "qid": item["qid"],
                "q_type": item["q_type"],
                "answerable": answerable,
                "retrieved": [[cid, float(score)] for cid, score in hits[:depth]],
                "retrieved_urls": urls[:depth],
                "first_rank": first_rank,
                "recall": recall,
                "rr": rr,
                "latency_ms": latency_ms,
                "top1_score": float(hits[0][1]) if hits else None,
            }
        )
    return rows


def _summarize(group):
    """Metrics for one group of per-question rows (pandas DataFrame)."""
    import pandas as pd

    ans = group[group["answerable"]]
    return pd.Series(
        {
            "recall@5": ans["recall"].astype(float).mean() if len(ans) else float("nan"),
            "mrr": ans["rr"].astype(float).mean() if len(ans) else float("nan"),
            "latency_mean_ms": group["latency_ms"].mean(),
            "latency_p95_ms": group["latency_ms"].quantile(0.95),
            "n": int(len(group)),
            "n_answerable": int(len(ans)),
        }
    )


def aggregate(rows: list[dict]):
    """Return (overall_df, by_qtype_df): mean recall@5, MRR, mean & p95 latency, n.

    Recall@5 and MRR are averaged over answerable questions only (NaN for the
    out_of_scope group); latency is averaged over all questions.
    """
    import pandas as pd

    df = pd.DataFrame(rows)
    cols = ["method", "qid", "q_type", "answerable", "recall", "rr", "latency_ms"]
    df = df[cols]
    order = list(dict.fromkeys(df["method"]))  # keep the order methods were run in

    overall = df.groupby("method", sort=False)[cols[1:]].apply(_summarize).reset_index()
    by_qtype = df.groupby(["method", "q_type"], sort=False)[cols[1:]].apply(_summarize).reset_index()

    overall["method"] = pd.Categorical(overall["method"], order, ordered=True)
    by_qtype["method"] = pd.Categorical(by_qtype["method"], order, ordered=True)
    qorder = [q for q in Q_TYPE_ORDER if q in set(by_qtype["q_type"])] + sorted(
        set(by_qtype["q_type"]) - set(Q_TYPE_ORDER)
    )
    by_qtype["q_type"] = pd.Categorical(by_qtype["q_type"], qorder, ordered=True)
    overall = overall.sort_values("method").reset_index(drop=True)
    by_qtype = by_qtype.sort_values(["method", "q_type"]).reset_index(drop=True)
    for d in (overall, by_qtype):
        d["method"] = d["method"].astype(str)
        d["n"] = d["n"].astype(int)
        d["n_answerable"] = d["n_answerable"].astype(int)
    by_qtype["q_type"] = by_qtype["q_type"].astype(str)
    return overall, by_qtype


def _bar_style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax, groups: list[str], methods: list[str], values: dict, fmt: str) -> None:
    """Draw one bar per method inside each group, with value labels above bars."""
    n = len(methods)
    width = 0.8 / max(n, 1)
    for j, m in enumerate(methods):
        xs = [i - 0.4 + width * (j + 0.5) for i in range(len(groups))]
        ys = [values.get((m, g), float("nan")) for g in groups]
        bars = ax.bar(
            xs, ys, width=width * 0.92, color=method_color(m, methods), label=m,
            edgecolor="white", linewidth=1.0,
        )
        for b, y in zip(bars, ys):
            if y == y:  # not NaN
                ax.annotate(fmt.format(y), (b.get_x() + b.get_width() / 2, y), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=7, color=TEXT_PRIMARY)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)


def plot_results(by_qtype_df, out_prefix: str, overall_df=None) -> list[Path]:
    """Bar charts of Recall@5 / MRR per method grouped by q_type, plus a latency chart.

    Writes ``<out_prefix>_recall.png``, ``<out_prefix>_mrr.png`` and
    ``<out_prefix>_latency.png``; returns the paths written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_prefix = str(out_prefix)
    Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(by_qtype_df["method"]))
    ans = by_qtype_df[by_qtype_df["n_answerable"] > 0]
    groups = list(dict.fromkeys(ans["q_type"]))
    if overall_df is not None:
        groups = groups + ["overall"]
    written: list[Path] = []

    for metric, title in (("recall@5", "Recall@5"), ("mrr", "MRR@10")):
        values = {(r["method"], r["q_type"]): r[metric] for _, r in ans.iterrows()}
        if overall_df is not None:
            values.update({(r["method"], "overall"): r[metric] for _, r in overall_df.iterrows()})
        fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
        _grouped_bars(ax, groups, methods, values, "{:.2f}")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(title, color=TEXT_SECONDARY)
        ax.set_title(f"{title} by question type", color=TEXT_PRIMARY, fontsize=11, loc="left")
        _bar_style(ax)
        ax.legend(frameon=False, fontsize=8, ncol=len(methods), loc="upper left", bbox_to_anchor=(0, -0.1))
        fig.tight_layout()
        path = Path(f"{out_prefix}_{metric.replace('@', '')}.png")
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    # latency: mean per method (bars) -- computed from overall_df if given, else from by_qtype
    if overall_df is not None:
        lat = {r["method"]: r["latency_mean_ms"] for _, r in overall_df.iterrows()}
        p95 = {r["method"]: r["latency_p95_ms"] for _, r in overall_df.iterrows()}
    else:
        g = by_qtype_df.groupby("method", sort=False)
        lat = (g.apply(lambda d: (d["latency_mean_ms"] * d["n"]).sum() / d["n"].sum())).to_dict()
        p95 = {}
    fig, ax = plt.subplots(figsize=(6, 3.4), dpi=150)
    bars = ax.bar(methods, [lat[m] for m in methods], width=0.55,
                  color=[method_color(m, methods) for m in methods], edgecolor="white")
    for b, m in zip(bars, methods):
        label = f"{lat[m]:.1f} ms" + (f"\np95 {p95[m]:.1f}" if m in p95 else "")
        ax.annotate(label, (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7, color=TEXT_PRIMARY)
    ax.set_ylabel("mean latency per query (ms)", color=TEXT_SECONDARY)
    ax.set_title("Retrieval latency (CPU)", color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.margins(y=0.25)
    _bar_style(ax)
    fig.tight_layout()
    path = Path(f"{out_prefix}_latency.png")
    fig.savefig(path)
    plt.close(fig)
    written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrievers.")
    parser.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid", "hybrid_rerank"])
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--model", default=None, help="dense model name override")
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--mrr-depth", type=int, default=MRR_DEPTH)
    parser.add_argument("--tag", default="main")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    chunks = load_chunks(args.chunks)
    lookup = chunk_lookup(chunks)
    eval_items = read_jsonl(args.eval)
    print(f"[eval] {len(chunks)} chunks, {len(eval_items)} questions, methods={args.methods}")

    kwargs = {"model_name": args.model} if args.model else {}
    all_rows: list[dict] = []
    for name in args.methods:
        retriever = build_retriever(name, chunks, **kwargs)
        rows = evaluate_retriever(retriever, eval_items, lookup, k=args.k, mrr_depth=args.mrr_depth)
        for r in rows:
            r["method"] = name
            r["model"] = None if name == "bm25" else (args.model or DEFAULT_DENSE_MODEL)
        all_rows.extend(rows)
        ans = [r for r in rows if r["answerable"]]
        if ans:
            print(f"[eval] {name:14s} Recall@{args.k}={sum(r['recall'] for r in ans) / len(ans):.3f}  "
                  f"MRR={sum(r['rr'] for r in ans) / len(ans):.3f}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    overall, by_qtype = aggregate(all_rows)
    overall_path = out / f"retrieval_{args.tag}_overall.csv"
    by_qtype_path = out / f"retrieval_{args.tag}_by_qtype.csv"
    runs_path = out / f"retrieval_{args.tag}_runs.jsonl"
    overall.to_csv(overall_path, index=False, float_format="%.4f")
    by_qtype.to_csv(by_qtype_path, index=False, float_format="%.4f")
    write_jsonl(all_rows, runs_path)
    figs = plot_results(by_qtype, str(out / "figures" / f"retrieval_{args.tag}"), overall_df=overall)

    print()
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print()
    for p in (overall_path, by_qtype_path, runs_path, *figs):
        print(f"[eval] wrote {p}")


if __name__ == "__main__":
    main()
