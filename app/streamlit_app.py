"""Streamlit demo for the USCIS Smart RAG Assistant.  Owner: [A]

Run:
    streamlit run app/streamlit_app.py -- --chunks data/processed/chunks.jsonl

UI: question box, retriever / top-k / backend controls in the sidebar, answer with
numbered citations, a clearly different abstention state, cited sources (title, link,
chunk_id, excerpt + full text), and a permanent "not legal advice" disclaimer.

All pipeline logic lives in app/backend.py (unit-tested); this file only renders.
The "real backend" toggle runs B's retriever and C's generate/verify; any stage that is
not ready (NotImplementedError, no API key, ...) falls back to a keyword-based fake of
the same shape, with a visible notice.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from app.backend import KeywordRetriever, display_answer, run_pipeline, source_cards  # noqa: E402
from src.common.io import DEFAULT_CHUNKS, chunk_lookup, load_chunks  # noqa: E402
from src.retrieval import METHODS  # noqa: E402

DISCLAIMER = (
    "This assistant provides general information from USCIS web pages (snapshot: mid-2025). "
    "It is not legal advice."
)
REASON_TEXT = {
    "model_insufficient": "the retrieved passages do not contain the answer",
    "low_score": "no sufficiently relevant passage was retrieved",
    "no_supported_sentences": "no sentence of the draft answer was supported by its sources",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--threshold-file", default="results/thresholds.json")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


@st.cache_resource
def get_corpus(path: str):
    chunks = load_chunks(path)
    return chunks, chunk_lookup(chunks), KeywordRetriever(chunks)


@st.cache_resource
def get_real_retriever(name: str, path: str):
    from src.retrieval import build_retriever

    chunks, _, _ = get_corpus(path)
    return build_retriever(name, chunks)


def load_thresholds(path: str) -> dict[str, float]:
    try:
        from src.rag.verify import load_thresholds as _load

        return _load(path)
    except Exception:  # noqa: BLE001 - missing/invalid file just disables the score check
        return {}


def render_answer(result: dict, lookup: dict[str, dict]) -> None:
    """Answer (or abstention notice) and the cited sources."""
    if result.get("abstained"):
        reason = REASON_TEXT.get(result.get("abstain_reason"), result.get("abstain_reason"))
        st.warning(f"**No answer given.** {result['verified_answer']}", icon="🛑")
        st.caption(f"Abstained because {reason}.")
        return

    st.subheader("Answer")
    st.success(display_answer(result), icon="✅")
    cards = source_cards(result, lookup)
    st.subheader(f"Sources ({len(cards)})")
    for card in cards:
        with st.container(border=True):
            st.markdown(f"**[{card['n']}] [{card['title']}]({card['url']})**")
            st.caption(f"{card['url']}  ·  chunk_id `{card['chunk_id']}`"
                       + (f"  ·  section: {card['section']}" if card["section"] else ""))
            st.write(card["excerpt"])
            with st.expander("Full chunk text"):
                st.text(card["text"])


def render_retrieved(result: dict, lookup: dict[str, dict]) -> None:
    st.sidebar.markdown("**Retrieved chunks**")
    rows = [{"chunk_id": cid, "score": round(score, 4), "title": lookup.get(cid, {}).get("title", "")}
            for cid, score in result.get("retrieved", [])]
    if rows:
        st.sidebar.dataframe(rows, hide_index=True)
    else:
        st.sidebar.caption("none")


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="USCIS Smart RAG Assistant", layout="wide")
    st.title("USCIS Smart RAG Assistant (I-485 / I-765)")
    st.info(DISCLAIMER, icon="ℹ️")

    st.sidebar.header("Settings")
    method = st.sidebar.selectbox("Retriever", METHODS, index=METHODS.index("hybrid"))
    k = st.sidebar.slider("Top-k passages", min_value=1, max_value=10, value=5)
    use_real = st.sidebar.toggle(
        "Use real backend", value=False,
        help="Off: keyword-based fake (no API calls, no keys). On: B's retriever + C's generate/verify; "
             "stages that are not ready fall back to the fake with a notice.")
    st.sidebar.caption(f"Corpus: `{args.chunks}`")

    chunks, lookup, scorer = get_corpus(args.chunks)
    question = st.text_input("Your question", placeholder="Can I work while my I-485 is pending?")
    if not question.strip():
        return

    with st.spinner("Searching USCIS pages…"):
        run = run_pipeline(
            question.strip(), method, k, use_real, chunks, lookup, scorer,
            thresholds=load_thresholds(args.threshold_file) if use_real else None,
            build_retriever=lambda name, _chunks: get_real_retriever(name, args.chunks),
        )

    mode = " · ".join(f"{s}: {m}" for s, m in run.stages.items())
    if not use_real:
        st.caption(f"Demo mode (fake backend, keyword overlap; no LLM) · {mode}")
    else:
        st.caption(f"Backend · {mode}")
        for note in run.notices:
            st.info(note, icon="⚠️")

    render_answer(run.result, lookup)
    render_retrieved(run.result, lookup)


if __name__ == "__main__":
    main()
