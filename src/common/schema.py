"""Shared data contracts (see "Data format contract" in CLAUDE.md).

Do NOT change these fields without notifying the whole team first.
"""

from __future__ import annotations

from typing import Any

CHUNK_FIELDS: dict[str, type] = {
    "chunk_id": str,
    "doc_id": str,
    "title": str,
    "url": str,
    "section": str,
    "text": str,
}

EVAL_FIELDS: dict[str, type] = {
    "qid": str,
    "question": str,
    "q_type": str,
    "gold_urls": list,
    "answerable": bool,
    "reference_answer": str,
}

Q_TYPES: tuple[str, ...] = ("exact", "paraphrase", "cross_form", "out_of_scope")


def _check_fields(record: dict[str, Any], fields: dict[str, type], kind: str) -> list[str]:
    errors = []
    missing = set(fields) - set(record)
    extra = set(record) - set(fields)
    if missing:
        errors.append(f"{kind}: missing fields {sorted(missing)}")
    if extra:
        errors.append(f"{kind}: unexpected fields {sorted(extra)}")
    for name, typ in fields.items():
        if name in record and not isinstance(record[name], typ):
            errors.append(
                f"{kind}: field '{name}' should be {typ.__name__}, got {type(record[name]).__name__}"
            )
    return errors


def validate_chunk(record: dict[str, Any]) -> list[str]:
    """Return a list of human-readable errors (empty list means valid)."""
    errors = _check_fields(record, CHUNK_FIELDS, "chunk")
    if not errors and not record["text"].strip():
        errors.append(f"chunk {record['chunk_id']}: empty text")
    return errors


def validate_eval_item(record: dict[str, Any]) -> list[str]:
    """Return a list of human-readable errors (empty list means valid)."""
    errors = _check_fields(record, EVAL_FIELDS, "eval")
    if errors:
        return errors
    qid = record["qid"]
    if record["q_type"] not in Q_TYPES:
        errors.append(f"eval {qid}: q_type must be one of {Q_TYPES}")
    if not all(isinstance(u, str) for u in record["gold_urls"]):
        errors.append(f"eval {qid}: gold_urls must be a list of strings")
    if record["answerable"] and not record["gold_urls"]:
        errors.append(f"eval {qid}: answerable question needs at least one gold url")
    if record["q_type"] == "out_of_scope" and record["answerable"]:
        errors.append(f"eval {qid}: out_of_scope questions must have answerable=false")
    if not record["question"].strip():
        errors.append(f"eval {qid}: empty question")
    return errors
