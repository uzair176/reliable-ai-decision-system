"""Evidence-grounding helpers for the Step 2.4 answer-generation layer.

The model selects evidence and drafts an answer in one request. This module
checks that quoted evidence and citations occur in the retrieved excerpts.
"""

from __future__ import annotations

import re


INSUFFICIENT_INFORMATION = "Not enough information in the documents."


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _section(text: str, start: str, end: str) -> str:
    match = re.search(re.escape(start) + r"\s*(.*?)\s*" + re.escape(end), text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _citations(answer: str) -> list[str]:
    for line in answer.splitlines():
        if line.lower().strip().startswith("sources:"):
            return [part.strip() for part in line.split(":", 1)[1].split(",") if part.strip()]
    return []


def parse_model_draft(draft: str) -> tuple[str, str]:
    """Return the model's hidden evidence selection and public answer draft."""
    return _section(draft, "<evidence>", "</evidence>"), _section(draft, "<answer>", "</answer>")


def verify_and_finalize(draft: str, retrieved_chunks: list[dict]) -> str:
    """Return a grounded answer, or abstain when the draft fails verification."""
    evidence, answer = parse_model_draft(draft)
    if not answer or _normalize(answer) == _normalize(INSUFFICIENT_INFORMATION):
        return INSUFFICIENT_INFORMATION

    citations = _citations(answer)
    retrieved_by_source = {chunk["source"]: chunk["text"] for chunk in retrieved_chunks}
    if not evidence or not citations or any(source not in retrieved_by_source for source in citations):
        return INSUFFICIENT_INFORMATION

    # Provenance check: evidence must be a literal excerpt from a cited chunk.
    normalized_evidence = _normalize(evidence)
    if len(normalized_evidence) < 8 or not any(
        normalized_evidence in _normalize(retrieved_by_source[source]) for source in citations
    ):
        return INSUFFICIENT_INFORMATION
    return answer.strip()
