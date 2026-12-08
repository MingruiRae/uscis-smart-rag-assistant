"""Streamlit demo for the USCIS Smart RAG Assistant.  Owner: [A]

Run:
    streamlit run app/streamlit_app.py -- --chunks data/processed/chunks.jsonl

UI: question box, retriever dropdown, answer with citations, source links,
abstention notice, and a permanent "not legal advice" disclaimer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from src.common.io import DEFAULT_CHUNKS, chunk_lookup, load_chunks  # noqa: E402
from src.retrieval import METHODS, build_retriever  # noqa: E402

DISCLAIMER = (
    "This assistant provides general information from USCIS web pages (snapshot: mid-2025). "
    "It is not legal advice."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    parser.add_argument("--threshold-file", default="results/thresholds.json")
    return parser.parse_args(sys.argv[1:])


@st.cache_resource
def get_chunks(path: str):
    chunks = load_chunks(path)
    return chunks, chunk_lookup(chunks)


@st.cache_resource
def get_retriever(name: str, path: str):
    chunks, _ = get_chunks(path)
    return build_retriever(name, chunks)


def render_answer(result: dict, lookup: dict[str, dict]) -> None:
    """Show answer, abstention notice and cited source links.

    TODO [A]: use result["verified_answer"] / result["abstained"] once verify.py is done;
    list each cited chunk as [title](url) with an expander showing the chunk text.
    """
    raise NotImplementedError


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="USCIS Smart RAG Assistant", layout="wide")
    st.title("USCIS Smart RAG Assistant (I-485 / I-765)")
    st.info(DISCLAIMER)

    method = st.selectbox("Retrieval method", METHODS, index=METHODS.index("hybrid"))
    question = st.text_input("Your question", placeholder="Can I work while my I-485 is pending?")
    if not question:
        return

    chunks, lookup = get_chunks(args.chunks)
    try:
        from src.rag import generate

        retriever = get_retriever(method, args.chunks)
        result = generate.answer(question, retriever, lookup)
        render_answer(result, lookup)
    except NotImplementedError as exc:
        st.warning(f"Pipeline component not implemented yet: {exc!r}")


if __name__ == "__main__":
    main()
