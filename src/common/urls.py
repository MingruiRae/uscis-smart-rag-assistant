"""URL normalization shared by the corpus builder and the evaluation set.

``doc_id`` in chunks.jsonl and every entry of ``gold_urls`` in eval_set.jsonl
MUST be produced by :func:`normalize_url`, otherwise retrieval hits will not
match gold labels.
"""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit


def normalize_url(url: str) -> str:
    """Return a canonical form of a USCIS URL.

    Rules (keep in sync with CLAUDE.md):
      * strip surrounding whitespace
      * force scheme ``https``
      * lowercase host and path
      * drop query string and fragment
      * collapse duplicate slashes and remove the trailing slash (except root)

    >>> normalize_url("http://WWW.USCIS.gov/I-485/?utm=x#top")
    'https://www.uscis.gov/i-485'
    """
    if not url:
        return ""
    url = url.strip()
    if "://" not in url:
        url = "https://" + url.lstrip("/")
    parts = urlsplit(url)
    host = parts.netloc.lower()
    path = parts.path.lower()
    while "//" in path:
        path = path.replace("//", "/")
    if len(path) > 1:
        path = path.rstrip("/")
    if not path:
        path = "/"
    return urlunsplit(("https", host, path, "", ""))
