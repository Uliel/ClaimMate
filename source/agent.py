"""Conversational AI agent logic for grounded policy guidance and tool orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PolicyholderProfile:
    """Optional policyholder context provided via the UI sidebar or conversation.

    Attributes:
        hmo: Name of the policyholder's HMO (kupat cholim), if known.
        plan_tier: Supplemental insurance (Shaban) plan tier, if known.
        prior_consultations_used: Specialist consultations already claimed this year.
    """

    hmo: str | None = None
    plan_tier: str | None = None
    prior_consultations_used: int | None = None


@dataclass
class ChatMessage:
    """Single message in the multi-turn assistant conversation.

    Attributes:
        role: Speaker role (``"user"`` or ``"assistant"``).
        content: Plain-text or markdown message content.
    """

    role: str
    content: str


@dataclass
class AgentResponse:
    """Structured response produced by one turn of the AI agent.

    Attributes:
        reply: Assistant reply (clarifying question, grounded calculation, or refusal).
        citations: Source filenames in ``data/`` that support the reply.
    """

    reply: str
    citations: list[str] = field(default_factory=list)


def run_agent_turn(
    user_message: str,
    history: list[ChatMessage],
    profile: PolicyholderProfile | None = None,
    data_dir: str = "data",
) -> AgentResponse:
    """Process one user turn and return a grounded reply with source citations.

    Retrieves official clauses via ``source.knowledge_base``, asks clarifying
    questions when required details are missing, delegates arithmetic to
    ``source.calculator`` using only retrieved policy figures, and refuses to
    guess when a topic or rule is absent from ``data/``.
    """
    pass
