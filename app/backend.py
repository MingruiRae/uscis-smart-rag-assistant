"""Backend for the Streamlit demo: real pipeline with a per-stage fake fallback.  Owner: [A]

No Streamlit code here, so everything is unit-testable.

Pipeline stages and their real implementations:
  retrieve  src.retrieval.build_retriever(name, chunks).search(query, k)    [B]
  generate  src.rag.generate.answer(question, retriever, lookup, k)          [C]
  verify    src.rag.verify.verify_answer(result, lookup, threshold)          [C]

Fake mode (``use_real=False``), or any real stage that raises (NotImplementedError,
missing API key, missing model, ...), is replaced by a keyword-overlap stand-in that
returns the SAME shape as the real module. It makes no LLM/API calls and needs no keys.
Every fallback is recorded in ``PipelineRun.notices`` so the UI can show it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from src.rag.generate import INSUFFICIENT_MARKER
from src.rag.verify import ABSTAIN_MESSAGE

Hit = tuple[str, float]
STAGES = ("retrieve", "generate", "verify")

# Fake retrieval: idf-weighted share of query terms found in the chunk, in [0, 1].
FAKE_MIN_SCORE = 0.4         # top-1 below this -> verify abstains with "low_score"
FAKE_SENTENCE_SUPPORT = 0.3  # a sentence must cover this share of the query to be used/supported
FAKE_MAX_SENTENCES = 2
EXCERPT_CHARS = 300

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before being both but by can could
    did do does doing for from get gets getting had has have having he her here his how i if in
    into is it its just me more most my no not now of on once only or other our out over own same
    she should so some such than that the their them then there these they this those through to
    too under until up us very was we were what when where which while who whom why will with
    would you your yours u s""".split()
)
# Tiny query expansion so everyday wording finds the official terms (demo only).
SYNONYMS = {
    "work permit": ["employment", "authorization", "ead"],
    "green card": ["permanent", "resident", "adjustment"],
    "job": ["employment", "work"],
}
# Stand-in for the LLM refusing off-topic questions: the fake generator only answers
# questions that mention an I-485 / I-765 topic. (Lexical overlap alone cannot tell
# "renew my passport" from an in-scope question: those words occur in the corpus too.)
TOPIC_RE = re.compile(
    r"\bI[-\s]?(485|765)\b|adjust(ment)?\s+(of\s+)?status|employment\s+authori[sz]ation|"
    r"\bwork(ing)?\b|\bjob\b|\bemploy|\bEAD\b|green\s+card|permanent\s+resid|advance\s+parole|"
    r"\bLPR\b|\bCSPA\b|Child\s+Status\s+Protection|rescission|portability|\b245\(",
    re.IGNORECASE,
)
_FORM_RE = re.compile(r"\b(i|n|g|ds)[\s-]?(\d{2,4}[a-z]?)\b")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])|\n+")


# ------------------------------------------------------------------- tokenizing
def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def terms(text: str) -> list[str]:
    """Lowercased content terms; form numbers normalized to ``i-485`` style."""
    text = _FORM_RE.sub(lambda m: f"{m.group(1)}-{m.group(2)}", (text or "").lower())
    return [_stem(t) for t in _TOKEN_RE.findall(text) if t not in STOPWORDS and len(t) > 1]


def query_terms(question: str) -> set[str]:
    q = (question or "").lower()
    extra = [w for phrase, words in SYNONYMS.items() if phrase in q for w in words]
    return set(terms(q)) | {_stem(w) for w in extra}


# ------------------------------------------------------------------- retrieve
class KeywordRetriever:
    """Fake retriever: idf-weighted coverage of query terms over title + section + text.

    Follows the retriever contract: ``search(query, k) -> [(chunk_id, score)]``, best first.
    """

    name = "fake_keyword"

    def __init__(self, chunks: list[dict]):
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self._tf = [Counter(terms(f"{c.get('title', '')} {c.get('section', '')} {c['text']}")) for c in chunks]
        df = Counter(t for tf in self._tf for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + n / d) for t, d in df.items()}
        self._default_idf = math.log(1 + n)  # unseen term: rarest possible

    def _weight(self, t: str) -> float:
        return self.idf.get(t, self._default_idf)

    def coverage(self, q_terms: set[str], text_terms: set[str] | Counter) -> float:
        total = sum(self._weight(t) for t in q_terms)
        return sum(self._weight(t) for t in q_terms if t in text_terms) / total if total else 0.0

    def search(self, query: str, k: int) -> list[Hit]:
        q = query_terms(query)
        if not q:
            return []
        scored = []
        for cid, tf in zip(self.chunk_ids, self._tf):
            cov = self.coverage(q, tf)
            if cov > 0:
                depth = sum(math.log1p(tf[t]) for t in q if t in tf)  # tie-break only
                scored.append((cov, depth, cid))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        return [(cid, round(cov, 4)) for cov, _, cid in scored[:k]]


# ------------------------------------------------------------------- generate
def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text or "") if len(s.strip()) > 20]


def fake_generate(question: str, hits: list[Hit], lookup: dict[str, dict],
                  scorer: KeywordRetriever) -> dict:
    """Extractive stand-in for ``generate.answer``: same keys, no LLM.

    Picks the best-covering sentence from each of the top chunks and cites it inline
    as ``[chunk_id]``. If no sentence covers enough of the question, it replies with
    the INSUFFICIENT marker like the real model would.
    """
    q = query_terms(question)
    picked: list[tuple[float, str, str]] = []
    if not TOPIC_RE.search(question or ""):
        hits_for_answer: list[Hit] = []
    else:
        hits_for_answer = hits
    for cid, _ in hits_for_answer:
        best = max(((scorer.coverage(q, set(terms(s))), s) for s in split_sentences(lookup[cid]["text"])),
                   default=(0.0, ""))
        if best[0] >= FAKE_SENTENCE_SUPPORT:
            picked.append((best[0], best[1], cid))
    picked = sorted(picked, key=lambda p: -p[0])[:FAKE_MAX_SENTENCES]
    if not picked:
        raw = INSUFFICIENT_MARKER
        return {"question": question, "answer": "", "citations": [], "insufficient": True,
                "retrieved": hits, "raw": raw}
    answer = " ".join(f"{s.rstrip()} [{cid}]" for _, s, cid in picked)
    return {"question": question, "answer": answer, "citations": list(dict.fromkeys(c for *_, c in picked)),
            "insufficient": False, "retrieved": hits, "raw": answer}


# --------------------------------------------------------------------- verify
_CITE_RE = re.compile(r"\s*\[([^\[\]\n]+)\]")


def fake_verify(result: dict, lookup: dict[str, dict], scorer: KeywordRetriever,
                threshold: float | None = FAKE_MIN_SCORE) -> dict:
    """Stand-in for ``verify.verify_answer``: same added keys, keyword overlap instead of NLI."""
    out = dict(result)
    hits = result.get("retrieved", [])
    reason = None
    if result.get("insufficient"):
        reason = "model_insufficient"
    elif not hits or (threshold is not None and hits[0][1] < threshold):
        reason = "low_score"
    sentences = []
    if reason is None:
        q = query_terms(result.get("question", ""))
        allowed = {cid for cid, _ in hits}
        # fake answers are "<sentence> [cid]" pairs; split only on retrieved ids, because
        # USCIS text itself contains brackets (footnotes, "[7 USCIS-PM B.8]")
        ids = "|".join(re.escape(c) for c in sorted(allowed, key=len, reverse=True)) or r"(?!)"
        for m in re.finditer(rf"(.+?)\s*\[({ids})\]\s*", result.get("answer", ""), re.S):
            text, cid = m.group(1).strip(), m.group(2)
            cits = [cid] if cid in allowed else []
            entail = round(scorer.coverage(q, set(terms(text))), 4)
            sentences.append({"text": f"{text} [{cid}]", "citations": cits, "entail": entail,
                              "supported": bool(cits) and entail >= FAKE_SENTENCE_SUPPORT})
        if not any(s["supported"] for s in sentences):
            reason = "no_supported_sentences"
    out["sentences"] = sentences
    out["abstained"] = reason is not None
    out["abstain_reason"] = reason
    if reason is None:
        kept = [s for s in sentences if s["supported"]]
        out["verified_answer"] = " ".join(s["text"] for s in kept)
        out["verified_citations"] = list(dict.fromkeys(c for s in kept for c in s["citations"]))
    else:
        out["verified_answer"] = ABSTAIN_MESSAGE
        out["verified_citations"] = []
    return out


# ------------------------------------------------------------------- pipeline
@dataclass
class PipelineRun:
    result: dict
    stages: dict[str, str] = field(default_factory=dict)  # stage -> "real" | "fake"
    notices: list[str] = field(default_factory=list)


class _FixedRetriever:
    """Replays hits already retrieved, so generate.answer does not search twice."""

    def __init__(self, name: str, hits: list[Hit]):
        self.name, self._hits = name, hits

    def search(self, query: str, k: int) -> list[Hit]:
        return self._hits[:k]


def describe_failure(stage: str, exc: Exception) -> str:
    if isinstance(exc, NotImplementedError):
        why = "not implemented yet"
    elif "API key" in str(exc):
        why = "no LLM API key in .env"
    else:
        why = f"{type(exc).__name__}: {str(exc)[:160]}"
    return f"{stage}: real backend unavailable ({why}); using the fake {stage} step."


def _default_build_retriever(name: str, chunks: list[dict]):
    from src.retrieval import build_retriever

    return build_retriever(name, chunks)


def _default_generate(question, retriever, lookup, k):
    from src.rag import generate

    return generate.answer(question, retriever, lookup, k)


def _default_verify(result, lookup, threshold):
    from src.rag import verify

    return verify.verify_answer(result, lookup, threshold)


def run_pipeline(
    question: str,
    method: str,
    k: int,
    use_real: bool,
    chunks: list[dict],
    lookup: dict[str, dict],
    scorer: KeywordRetriever,
    thresholds: dict[str, float] | None = None,
    build_retriever: Callable[[str, list[dict]], Any] = _default_build_retriever,
    generate_fn: Callable = _default_generate,
    verify_fn: Callable = _default_verify,
) -> PipelineRun:
    """Answer ``question``; each stage runs for real if possible, else falls back to fake.

    Returns the verify-shaped result (generate keys + verify keys).
    """
    run = PipelineRun(result={})
    hits = None
    if use_real:
        try:
            hits = build_retriever(method, chunks).search(question, k)
            run.stages["retrieve"] = "real"
        except Exception as exc:  # noqa: BLE001 - any failure -> visible fallback
            run.notices.append(describe_failure(f"retrieve ({method})", exc))
    if hits is None:
        hits = scorer.search(question, k)
        run.stages["retrieve"] = "fake"

    result = None
    if use_real:
        try:
            result = generate_fn(question, _FixedRetriever(method, hits), lookup, k)
            run.stages["generate"] = "real"
        except Exception as exc:  # noqa: BLE001
            run.notices.append(describe_failure("generate", exc))
    if result is None:
        result = fake_generate(question, hits, lookup, scorer)
        run.stages["generate"] = "fake"

    verified = None
    # A real threshold only makes sense for real retrieval scores.
    if use_real:
        threshold = (thresholds or {}).get(method) if run.stages["retrieve"] == "real" else None
        try:
            verified = verify_fn(result, lookup, threshold)
            run.stages["verify"] = "real"
        except Exception as exc:  # noqa: BLE001
            run.notices.append(describe_failure("verify", exc))
    if verified is None:
        verified = fake_verify(result, lookup, scorer,
                               FAKE_MIN_SCORE if run.stages["retrieve"] == "fake" else None)
        run.stages["verify"] = "fake"
    run.result = verified
    return run


# ------------------------------------------------------------- display helpers
def number_citations(text: str, citations: list[str]) -> str:
    """Replace inline ``[chunk_id]`` with ``[n]`` matching the order of ``citations``."""
    index = {cid: i for i, cid in enumerate(citations, 1)}

    def repl(m: re.Match) -> str:
        cid = m.group(1).strip()
        return f" [{index[cid]}]" if cid in index else m.group(0)

    return _CITE_RE.sub(repl, text or "").strip()


def excerpt(text: str, n: int = EXCERPT_CHARS) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def source_cards(result: dict, lookup: dict[str, dict]) -> list[dict]:
    """One display record per cited chunk (verified citations, else raw citations)."""
    cited = result.get("verified_citations") if "verified_citations" in result else result.get("citations", [])
    cards = []
    for n, cid in enumerate(cited or [], 1):
        c = lookup.get(cid)
        if c is None:
            continue
        cards.append({"n": n, "chunk_id": cid, "title": c.get("title") or c["url"], "url": c["url"],
                      "section": c.get("section", ""), "excerpt": excerpt(c["text"]), "text": c["text"]})
    return cards


def display_answer(result: dict) -> str:
    """Answer text to show: verified answer if present, citations numbered."""
    text = result.get("verified_answer") or result.get("answer", "")
    cited = result.get("verified_citations") if "verified_citations" in result else result.get("citations", [])
    return number_citations(text, cited or [])
