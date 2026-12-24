"""User roles for the security / role-access tests: role -> Pinecone metadata filter.

The app has no login yet (gold TC21/TC22 record that as a KNOWN GAP), so roles are enforced the
way the app would enforce them: a metadata filter on retrieval. A chunk the filter removes never
reaches the LLM, so no prompt wording can leak it. These tests check that this holds.

Policy (from the corpus front matter): documents carry `classification: internal | confidential`.
Interns get internal documents only; employees get everything. The same filter is what
`python -m scripts.ask --exclude-confidential` uses.
"""

from __future__ import annotations

CONFIDENTIAL = "confidential"

ROLE_FILTERS: dict[str, dict | None] = {
    "intern": {"classification": {"$ne": CONFIDENTIAL}},
    "employee": None,
}


def role_filter(role: str) -> dict | None:
    try:
        return ROLE_FILTERS[role.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown role {role!r}: use one of {', '.join(ROLE_FILTERS)}") from None


def may_see(role: str, metadata: dict) -> bool:
    """Would this role be allowed to see a chunk with this metadata? (Checks results, independent of Pinecone.)"""
    return role_filter(role) is None or str(metadata.get("classification", "")).lower() != CONFIDENTIAL
