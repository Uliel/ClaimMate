"""Deterministic financial and quota calculations using policy values retrieved from ``data/``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ReimbursementResult:
    """Computed outcome for a specialist consultation reimbursement request.

    Attributes:
        eligible: Whether at least one consultation slot remains in the annual quota.
        reimbursement_amount: Exact payout amount in ILS (``0.0`` if ineligible).
        remaining_quota: Remaining consultations in the annual quota after this claim.
    """

    eligible: bool
    reimbursement_amount: float
    remaining_quota: int


def calculate_consultation_reimbursement(
    receipt_amount: float,
    prior_consultations_used: int,
    reimbursement_rate: float,
    per_visit_cap: float,
    annual_quota: int,
) -> ReimbursementResult:
    """Calculate exact specialist consultation reimbursement and remaining annual quota.

    All policy parameters (``reimbursement_rate``, ``per_visit_cap``, and
    ``annual_quota``) must be supplied by the caller from retrieved ``data/``
    documents rather than hardcoded.
    """
    pass
