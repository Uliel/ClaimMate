"""Official knowledge retrieval from local Kol Zchut and Ministry of Health documents."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DocumentPassage:
    """A retrieved passage from an official document in ``data/``.

    Attributes:
        source_file: Relative path or filename of the source document under ``data/``.
        section_heading: Section or heading title containing the passage, if available.
        text: Verbatim text excerpt from the official document.
    """

    source_file: str
    section_heading: str
    text: str


def search_keywords(
    query: str,
    data_dir: str = "data",
    max_results: int = 10,
) -> list[DocumentPassage]:
    """Run deterministic keyword search over official documents in ``data/``.

    Intended for the Right Pane direct search UI with no AI involvement.
    """
    pass


def retrieve_clauses(
    query: str,
    data_dir: str = "data",
    top_k: int = 5,
) -> list[DocumentPassage]:
    """Retrieve ranked official policy clauses from ``data/`` for RAG grounding.

    Supports specialist consultations, advanced diagnostic tests (MRI/CT),
    and scope or evidence verification without hardcoding policy figures.
    """
    pass
