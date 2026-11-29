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
    if receipt_amount < 0:
        raise ValueError("receipt_amount must be non-negative")
    if prior_consultations_used < 0:
        raise ValueError("prior_consultations_used must be non-negative")
    if not (0.0 <= reimbursement_rate <= 1.0):
        raise ValueError("reimbursement_rate must be between 0.0 and 1.0")
    if per_visit_cap < 0:
        raise ValueError("per_visit_cap must be non-negative")
    if annual_quota < 0:
        raise ValueError("annual_quota must be non-negative")

    if prior_consultations_used >= annual_quota:
        return ReimbursementResult(
            eligible=False,
            reimbursement_amount=0.0,
            remaining_quota=0,
        )

    raw_reimbursement = receipt_amount * reimbursement_rate
    reimbursement_amount = round(min(raw_reimbursement, per_visit_cap), 2)
    remaining_quota = annual_quota - prior_consultations_used - 1

    return ReimbursementResult(
        eligible=True,
        reimbursement_amount=reimbursement_amount,
        remaining_quota=remaining_quota,
    )
