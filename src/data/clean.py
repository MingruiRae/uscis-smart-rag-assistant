"""Cleaning and de-duplication of the raw USCIS ``content`` subset.  Owner: [A]

Pipeline (called by build_corpus.py, in this order):
  1. add_normalized_url  -- add ``doc_id`` = normalize_url(url)
  2. dedup_by_page_chunk -- keep newest ``created_at`` per (doc_id, chunk_num)
  3. strip_nav           -- strip_nav_boilerplate (site header at the top of a chunk), then
                           strip_nav_continuation (leftover TOC/menu ending in a breadcrumb)
  4. strip_page_footer   -- remove the site footer ("Was this page helpful?" ... "USA.gov")
  5. dedup_by_text       -- drop chunks whose normalized text hash was already seen
                           (the copy on the most specific, canonical page is kept)
  6. drop_short         -- drop chunks shorter than ``min_chars`` after cleaning

Each step takes and returns a pandas DataFrame with the raw dataset columns
(id, url, title, content, created_at, last_updated, immigration_category,
document_type, section, source, chunk_num, total_chunks) plus ``doc_id``.

CLI (for quick inspection on a parquet dump of the raw data):
    python -m src.data.clean --input data/raw/content.parquet --output data/raw/clean.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import re

import pandas as pd

from src.common.urls import normalize_url

# Header that starts many first chunks, e.g.
# "Skip to main content An official website of the United States government Here's how you know ..."
NAV_START = "Skip to main content"
NAV_MARKERS: tuple[str, ...] = (
    "Skip to main content",
    "An official website of the United States government",
    "Here's how you know",
)

# Observed layout of a navigation-prefixed first chunk (chunk_num == 1 in the raw data):
#   <top bar: Skip to main content / An official website ... / Here's how you know /
#    Español / Multilingual Resources / Sign In / Topics Forms Newsroom Citizenship Green Card Laws Tools>
#   [Main navigation / Skip to main content / <section menu links ...>]
#     or, on Policy Manual pages, [Policy Manual / Contents / ... / Book outline ... / <table of contents>]
#   Breadcrumb
#   Home <trail ...>            (one line)
#   <page H1>                   <- real body starts here
# The breadcrumb may be missing (home page, or a long Policy Manual TOC that fills the whole chunk).

# "Breadcrumb" line plus the one-line trail that follows it.
_BREADCRUMB_RE = re.compile(r"(?m)^[ \t]*Breadcrumb[ \t]*\r?\n[^\n]*(?:\n|$)")
# The fixed site top bar, ending at the "Tools" menu item. Bounded so it cannot run into the body.
_TOP_BAR_RE = re.compile(
    r"^Skip to main content\s+An official website of the United States government.{0,400}?\bTools\b",
    re.DOTALL,
)
# Minimal header (e.g. E-Verify pages, which have a different menu and no "Tools" item).
_MIN_HEADER_RE = re.compile(
    r"^Skip to main content\s+An official website of the United States government\s+Here['’]s how you know",
)
_MAIN_NAV_RE = re.compile(r"^\s*Main navigation\s+Skip to main content\b")
# Policy Manual sidebar header; when no breadcrumb follows, the rest of the chunk is TOC.
_POLICY_MANUAL_TOC_RE = re.compile(r"^\s*Policy Manual\s+Contents\s+Updates\b.{0,200}?Book outline for Policy Manual",
                                   re.DOTALL)
# Page-widget labels that sit between the H1 and the body.
_WIDGET_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:Alert Type \w+|Content navigation tabs|Guidance Resources \(\d+\).*)[ \t]*(?:\r?\n|$)"
)
# A "Breadcrumb" line followed by its trail ("Home ..." / Spanish "Inicio ..."). On this site the
# breadcrumb always precedes the page body, so everything up to the end of the trail is navigation.
_BREADCRUMB_TRAIL_RE = re.compile(r"(?m)^[ \t]*Breadcrumb[ \t]*\r?\n[ \t]*(?:Home|Inicio)\b[^\n]*(?:\n|$)")

# URLs that only re-serve content published at a canonical URL; they lose text-dedup ties.
_ALIAS_URL_RE = re.compile(r"^https://[^/]+/(?:book/export/|node/\d+)")

DEFAULT_MIN_CHARS = 200


def add_normalized_url(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``doc_id`` column = normalize_url(url)."""
    out = df.copy()
    out["doc_id"] = out["url"].map(normalize_url)
    return out


def dedup_by_page_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per (doc_id, chunk_num): the one with the newest ``created_at``.

    ``created_at`` may be missing or in mixed formats; unparseable values become NaT and
    lose to any parsed date. Ties are broken by ``id`` so the result is deterministic.
    The original ``created_at`` column is left untouched.
    """
    ts = _parse_dates(df["created_at"]) if "created_at" in df else pd.Series(pd.NaT, index=df.index)
    out = df.assign(_ts=ts, _id=df["id"].astype(str))
    # NaT first, so keep="last" picks the newest parsed date when one exists.
    out = out.sort_values(["doc_id", "chunk_num", "_ts", "_id"], na_position="first", kind="mergesort")
    out = out.drop_duplicates(["doc_id", "chunk_num"], keep="last")
    return out.drop(columns=["_ts", "_id"])


def _parse_dates(values: pd.Series) -> pd.Series:
    """Parse a column of dates in mixed formats/types to UTC timestamps (NaT if unparseable)."""
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC")
    if pd.api.types.is_datetime64_any_dtype(values):
        return values.dt.tz_localize("UTC")

    def one(v):
        if v is None or (isinstance(v, float) and pd.isna(v)) or (isinstance(v, str) and not v.strip()):
            return pd.NaT
        try:
            return pd.to_datetime(v, utc=True)
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    # Element-wise so one odd format cannot make pandas infer the wrong format for the rest.
    return pd.to_datetime(values.map(one), utc=True, errors="coerce")


def strip_nav_boilerplate(text: str) -> str:
    """Remove the USCIS site navigation/menu header from the start of ``text``.

    Returns ``text`` unchanged if it does not start with the navigation header.
    Rules (derived from the real first chunks; see the layout comment above):
      1. If a "Breadcrumb" line exists, cut everything up to and including the breadcrumb
         trail line; the body then starts with the page H1.
      2. Otherwise cut the fixed top bar (through "Tools") and an optional
         "Main navigation / Skip to main content" line. If what remains is the Policy Manual
         table of contents, the whole chunk is navigation and "" is returned.
      3. Widget labels ("Alert Type info", "Content navigation tabs", ...) are dropped.
    """
    if not isinstance(text, str) or not text.lstrip().startswith(NAV_START):
        return text
    body = text.lstrip()

    bc = _BREADCRUMB_RE.search(body)
    if bc:
        body = body[bc.end():]
    else:
        top = _TOP_BAR_RE.match(body) or _MIN_HEADER_RE.match(body)
        if top:
            body = body[top.end():]
            nav = _MAIN_NAV_RE.match(body)
            if nav:
                body = body[nav.end():]
            if _POLICY_MANUAL_TOC_RE.match(body):
                return ""
        else:
            body = body[len(NAV_START):]

    body = _WIDGET_LINE_RE.sub("", body)
    return body.strip()


def strip_nav_continuation(text: str) -> str:
    """Remove navigation that does not start at the top of the header.

    Covers chunks where :func:`strip_nav_boilerplate` does not apply because the text does not
    start with the English header:
      * Policy Manual chunk 2 when the TOC filled all of chunk 1: it starts with the rest of the
        TOC, then "Breadcrumb / Home ... / <H1>";
      * Spanish (/es/) pages, whose header is translated but keep the "Breadcrumb / Inicio ..." lines.
    Cuts everything through the breadcrumb trail. Returns ``text`` unchanged if there is no
    "Breadcrumb" line followed by a "Home"/"Inicio" trail.
    """
    if not isinstance(text, str):
        return text
    m = _BREADCRUMB_TRAIL_RE.search(text)
    if not m:
        return text
    return _WIDGET_LINE_RE.sub("", text[m.end():]).strip()


def strip_nav(text: str) -> str:
    """Full navigation removal used by the pipeline: header first, then any leftover breadcrumb block."""
    return strip_nav_continuation(strip_nav_boilerplate(text))


# Lines that make up the site footer (English, Spanish and the E-Verify / I-9 Central variant), e.g.
#   Last Reviewed/Updated: / 04/02/2025 / Was this page helpful? / Yes / No / Return to top /
#   Topics ... Tools / Contact USCIS / Agency description / USCIS.gov / An official website of the
#   U.S. Department of Homeland Security / Important links / About USCIS ... / The White House / USA.gov
# Policy Manual pages add "Page sub tree links / Current as of <date> / Previous / Next" before it.
_FOOTER_LINES = frozenset(
    s.casefold()
    for s in (
        # English
        "Was this page helpful?", "Yes", "No", "Return to top", "Topics", "Forms", "Newsroom",
        "Citizenship", "Green Card", "Laws", "Tools", "Contact USCIS", "Agency description", "USCIS.gov",
        "An official website of the U.S. Department of Homeland Security", "Important links",
        "About USCIS", "Accessibility", "Budget and Performance", "DHS Components",
        "Freedom of Information Act", "No FEAR Act Data", "Privacy and Legal Disclaimers", "Site Map",
        "Office of the Inspector General", "The White House", "USA.gov", "Page sub tree links",
        "Previous", "Next", "Careers", "FOIA Requests", "myE-Verify", "myUSCIS",
        # customer-survey popup appended after the footer
        "Your Opinion Matters", "No, thanks", "Yes, I'll Give Feedback",
        "¡Le agradecemos sus opiniones y comentarios!", "No, gracias", "Sí, voy a participar",
        # E-Verify / I-9 Central
        "E-Verify.gov", "Employers", "Employees", "About E-Verify", "Key Links", "E-Verify Contact Center",
        "Privacy Policy", "Would you be willing to answer a few questions about your experience?",
        "Provide Feedback",
        # Spanish
        "¿Fue útil esta página?", "Sí", "Arriba", "Temas", "Formularios", "Noticias", "Ciudadanía",
        "Residencia Permanente", "Leyes", "Herramientas", "Contáctenos",
        "Un sitio web oficial de U.S. Department of Homeland Security", "Acerca de USCIS",
        "Accesibilidad", "Presupuesto y Rendimiento", "Componentes de DHS",
        "Ley de Libertad de Información", "Datos de la Ley No FEAR",
        "Privacidad y Descargo de Responsabilidad Legal", "Mapa del Sitio",
        "Oficina del Inspector General", "Casa Blanca",
    )
)
_FOOTER_LINE_RE = re.compile(
    r"(?:Last Reviewed/Updated|Last Updated Date|Última Revisión/Actualización):?(?:\s*\d{1,2}/\d{1,2}/\d{4})?"
    r"|\d{1,2}/\d{1,2}/\d{4}|Current as of .+|Help us improve .+"
    r"|Thank you for visiting the USCIS website\. .+|This survey is designed .+"
    r"|Usted ha sido elegido\(a\) para participar .+|La encuesta está diseñada .+",
    re.IGNORECASE,
)
# A trailing run of footer-like lines is only removed if it contains one of these.
_FOOTER_STRONG = frozenset(
    s.casefold()
    for s in ("Was this page helpful?", "¿Fue útil esta página?", "Return to top", "Arriba",
              "Agency description", "Important links", "Page sub tree links", "USA.gov")
)


def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.replace("‑", "-")).strip().casefold()


def _is_footer_line(norm: str) -> bool:
    return not norm or norm in _FOOTER_LINES or bool(_FOOTER_LINE_RE.fullmatch(norm))


def strip_page_footer(text: str) -> str:
    """Remove the site footer ("Was this page helpful?" ... "USA.gov") from the end of ``text``.

    Removes the longest trailing run of lines that are all footer lines (see ``_FOOTER_LINES``),
    provided the run contains a strong footer marker (``_FOOTER_STRONG``). Chunks are split at a
    fixed size, so the footer may be cut anywhere: the last line may be a truncated footer line,
    and a chunk may consist of footer only (it then becomes ""). Returns ``text`` unchanged if it
    does not end with such a footer.
    """
    if not isinstance(text, str):
        return text
    lines = text.split("\n")
    norms = [_norm_line(line) for line in lines]
    cut = len(lines)
    # The final line may be a footer line truncated by the chunker (e.g. "Oficina del Inspect").
    last = norms[-1]
    if last and not _is_footer_line(last) and len(last) >= 2 and any(f.startswith(last) for f in _FOOTER_LINES):
        cut -= 1
    while cut > 0 and _is_footer_line(norms[cut - 1]):
        cut -= 1
    if not any(n in _FOOTER_STRONG for n in norms[cut:]):
        return text
    return "\n".join(lines[:cut]).rstrip()


def text_hash(text: str) -> str:
    """Hash of whitespace-collapsed, lowercased text (used for exact-duplicate removal)."""
    norm = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def dedup_by_text(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose ``text_hash(content)`` duplicates an earlier row.

    When the same text appears on several pages, keep the copy from the most specific page:
      1. canonical URLs before alias/export URLs (``_ALIAS_URL_RE``, e.g. /book/export/html/68600,
         a one-page export of the whole Policy Manual that duplicates every chapter page);
      2. pages with fewer ``total_chunks`` first (a chapter beats an aggregate page);
      3. then (doc_id, chunk_num, id), so the result is deterministic.
    """
    out = df.assign(
        _alias=df["doc_id"].str.contains(_ALIAS_URL_RE),
        _total=df["total_chunks"] if "total_chunks" in df else 0,
        _id=df["id"].astype(str),
    )
    out = out.sort_values(["_alias", "_total", "doc_id", "chunk_num", "_id"], kind="mergesort")
    hashes = out["content"].fillna("").map(text_hash)
    return out[~hashes.duplicated(keep="first")].drop(columns=["_alias", "_total", "_id"])


def drop_short(df: pd.DataFrame, min_chars: int = DEFAULT_MIN_CHARS) -> pd.DataFrame:
    """Drop rows whose cleaned ``content`` (whitespace-stripped) is shorter than ``min_chars``."""
    lengths = df["content"].fillna("").str.strip().str.len()
    return df[lengths >= min_chars]


def clean(df: pd.DataFrame, min_chars: int = DEFAULT_MIN_CHARS, verbose: bool = True) -> pd.DataFrame:
    """Run the full cleaning pipeline and print row counts after each step."""
    steps = [
        ("normalize_url", add_normalized_url),
        ("dedup_by_page_chunk", dedup_by_page_chunk),
        ("strip_nav", lambda d: d.assign(content=d["content"].map(strip_nav))),
        ("strip_footer", lambda d: d.assign(content=d["content"].map(strip_page_footer))),
        ("dedup_by_text", dedup_by_text),
        ("drop_short", lambda d: drop_short(d, min_chars)),
    ]
    if verbose:
        print(f"[clean] raw rows: {len(df)}")
    for name, fn in steps:
        df = fn(df)
        if verbose:
            print(f"[clean] after {name}: {len(df)}")
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, help="raw parquet file")
    parser.add_argument("--output", required=True, help="cleaned parquet file")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS)
    args = parser.parse_args()
    df = clean(pd.read_parquet(args.input), min_chars=args.min_chars)
    df.to_parquet(args.output, index=False)
    print(f"[clean] wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
