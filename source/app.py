"""Dual-pane Streamlit web interface for ClaimMate AI."""

from __future__ import annotations

from source.agent import PolicyholderProfile


def render_sidebar() -> PolicyholderProfile:
    """Render sidebar inputs for optional policyholder profile context.

    Returns:
        The current ``PolicyholderProfile`` stored in UI session state.
    """
    pass


def render_assistant_pane(profile: PolicyholderProfile) -> None:
    """Render the Left Pane conversational AI assistant and route turns to ``source.agent``."""
    pass


def render_search_pane() -> None:
    """Render the Right Pane deterministic keyword search routed directly to ``source.knowledge_base``."""
    pass


def main() -> None:
    """Initialize Streamlit state and render the sidebar and dual-pane layout."""
    pass
