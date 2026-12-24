"""Deterministic loan policy: plain code, no LLM.

Design rule for the whole project: an LLM may *read* and *explain* documents,
but every number that drives a decision comes from this module.

Pipeline:  CaseFacts -> run_checks() -> underwrite() -> decide()

Decision logic (first match wins for REJECT, then MANUAL_REVIEW):
  REJECT         any hard verification flag (possible fraud), credit score
                 < 580, DTI > 43%, or gross monthly income < $2,500
  MANUAL_REVIEW  any soft flag, credit score 580-639, DTI 36-43%,
                 or an incomplete file
  APPROVE        everything else
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel

from .schemas import BankStatementFields, CaseFacts, DocType


class Decision(str, Enum):
    APPROVE = "APPROVE"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    REJECT = "REJECT"


class Flag(str, Enum):
    # Hard flags: the documents contradict each other in a way that suggests
    # tampering or someone else's paperwork. They force a REJECT.
    NAME_MISMATCH = "NAME_MISMATCH"
    SALARY_MISMATCH = "SALARY_MISMATCH"
    BALANCE_INCONSISTENT = "BALANCE_INCONSISTENT"
    # Soft flags: something a human should look at. They force MANUAL_REVIEW.
    ID_EXPIRED = "ID_EXPIRED"
    ADDRESS_MISMATCH = "ADDRESS_MISMATCH"
    STATED_INCOME_MISMATCH = "STATED_INCOME_MISMATCH"
    MISSING_DOCUMENT = "MISSING_DOCUMENT"
    UNREADABLE_DOCUMENT = "UNREADABLE_DOCUMENT"  # uploaded, but extraction failed
    NO_PAYROLL_DEPOSITS = "NO_PAYROLL_DEPOSITS"


HARD_FLAGS = frozenset(
    {Flag.NAME_MISMATCH, Flag.SALARY_MISMATCH, Flag.BALANCE_INCONSISTENT}
)


class Reason(str, Enum):
    VERIFICATION_FAILED = "VERIFICATION_FAILED"
    NEEDS_REVIEW_FLAGS = "NEEDS_REVIEW_FLAGS"
    INCOMPLETE_FILE = "INCOMPLETE_FILE"
    CREDIT_SCORE_TOO_LOW = "CREDIT_SCORE_TOO_LOW"
    CREDIT_SCORE_BORDERLINE = "CREDIT_SCORE_BORDERLINE"
    DTI_TOO_HIGH = "DTI_TOO_HIGH"
    DTI_BORDERLINE = "DTI_BORDERLINE"
    INCOME_TOO_LOW = "INCOME_TOO_LOW"


@dataclass(frozen=True)
class PolicyConfig:
    min_credit_score: int = 580  # below -> reject
    review_credit_score: int = 640  # below -> manual review
    max_dti: float = 0.43  # above -> reject
    review_dti: float = 0.36  # above -> manual review
    min_gross_monthly_income: float = 2500.0  # below -> reject
    salary_tolerance: float = 0.10  # payslip net vs bank payroll deposits
    stated_income_tolerance: float = 0.15  # form income vs payslip x 12
    money_tolerance: float = 0.01  # cents-level float tolerance


DEFAULT_CONFIG = PolicyConfig()


class Metrics(BaseModel):
    gross_monthly_income: float
    existing_monthly_debt: float
    proposed_monthly_payment: float
    apr: float
    dti: float
    credit_score: int


class Outcome(BaseModel):
    decision: Decision
    flags: list[Flag]
    reasons: list[Reason]
    metrics: Metrics | None


# --------------------------------------------------------------------------
# Normalisation helpers
# --------------------------------------------------------------------------
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def normalize_name(raw: str) -> tuple[str, str]:
    """'ALVAREZ, MARIA G' / 'Maria G. Alvarez' / 'MARIA ALVAREZ' -> ('maria', 'alvarez')."""
    s = raw.strip()
    if "," in s:
        last, _, rest = s.partition(",")
        s = f"{rest.strip()} {last.strip()}"
    s = re.sub(r"[^a-z\s'-]", " ", s.lower())
    tokens = [t for t in s.split() if len(t) > 1 and t not in _NAME_SUFFIXES]
    if not tokens:
        return ("", "")
    if len(tokens) == 1:
        return (tokens[0], "")
    return (tokens[0], tokens[-1])


def names_match(a: str, b: str) -> bool:
    return normalize_name(a) == normalize_name(b)


_ADDRESS_ABBREVIATIONS = {
    "street": "st", "avenue": "ave", "boulevard": "blvd", "drive": "dr",
    "road": "rd", "lane": "ln", "court": "ct", "circle": "cir", "trail": "trl",
    "apartment": "apt", "suite": "ste",
    "north": "n", "south": "s", "east": "e", "west": "w",
}


def normalize_address(raw: str) -> str:
    s = re.sub(r"[.,#]", " ", raw.lower())
    tokens = [_ADDRESS_ABBREVIATIONS.get(t, t) for t in s.split()]
    return " ".join(tokens)


def addresses_match(a: str, b: str) -> bool:
    return normalize_address(a) == normalize_address(b)


# --------------------------------------------------------------------------
# Underwriting maths
# --------------------------------------------------------------------------
def apr_for_score(score: int) -> float:
    if score >= 740:
        return 0.075
    if score >= 680:
        return 0.095
    if score >= 640:
        return 0.12
    if score >= 580:
        return 0.15
    return 0.19


def monthly_payment(principal: float, apr: float, months: int) -> float:
    """Standard amortised loan payment."""
    r = apr / 12
    if r == 0:
        return principal / months
    return principal * r / (1 - (1 + r) ** -months)


def payroll_deposits(bs: BankStatementFields) -> list[float]:
    return [
        t.amount
        for t in bs.transactions
        if t.amount > 0
        and ("PAYROLL" in t.description.upper() or "DIRECT DEP" in t.description.upper())
    ]


def balance_consistent(bs: BankStatementFields, tol: float = 0.01) -> bool:
    """Opening + every transaction must reproduce each printed running balance
    and the printed closing balance."""
    running = bs.opening_balance
    for t in bs.transactions:
        running = round(running + t.amount, 2)
        if abs(running - t.balance) > tol:
            return False
    return abs(running - bs.closing_balance) <= tol


# --------------------------------------------------------------------------
# Checks, underwriting, decision
# --------------------------------------------------------------------------
def run_checks(
    facts: CaseFacts,
    cfg: PolicyConfig = DEFAULT_CONFIG,
    unreadable: frozenset[DocType] = frozenset(),
) -> list[Flag]:
    """`unreadable` = documents that were uploaded but could not be extracted.
    They are None in `facts`, but are reported separately from never-uploaded ones."""
    flags: list[Flag] = []
    app = facts.application

    if [d for d in facts.missing_documents() if d not in unreadable]:
        flags.append(Flag.MISSING_DOCUMENT)
    if unreadable:
        flags.append(Flag.UNREADABLE_DOCUMENT)

    # Same person on every document?
    printed_names = [
        facts.id_card.full_name if facts.id_card else None,
        facts.payslip.employee_name if facts.payslip else None,
        facts.bank_statement.account_holder_name if facts.bank_statement else None,
        facts.credit_report.full_name if facts.credit_report else None,
    ]
    if any(n is not None and not names_match(app.full_name, n) for n in printed_names):
        flags.append(Flag.NAME_MISMATCH)

    # Does the payslip agree with the money that actually hit the account?
    if facts.payslip and facts.bank_statement:
        deposits = payroll_deposits(facts.bank_statement)
        if not deposits:
            flags.append(Flag.NO_PAYROLL_DEPOSITS)
        else:
            avg = sum(deposits) / len(deposits)
            if abs(facts.payslip.net_pay - avg) / avg > cfg.salary_tolerance:
                flags.append(Flag.SALARY_MISMATCH)

    # Is the bank statement arithmetically possible?
    if facts.bank_statement and not balance_consistent(
        facts.bank_statement, cfg.money_tolerance
    ):
        flags.append(Flag.BALANCE_INCONSISTENT)

    if facts.id_card:
        if facts.id_card.expiry_date < app.application_date:
            flags.append(Flag.ID_EXPIRED)
        if not addresses_match(app.address, facts.id_card.address):
            flags.append(Flag.ADDRESS_MISMATCH)

    if facts.payslip:
        documented = facts.payslip.gross_pay * 12
        if abs(app.stated_annual_income - documented) / documented > cfg.stated_income_tolerance:
            flags.append(Flag.STATED_INCOME_MISMATCH)

    return flags


def underwrite(facts: CaseFacts) -> Metrics | None:
    """Needs the payslip (income) and credit report (debts, score)."""
    if facts.payslip is None or facts.credit_report is None:
        return None
    app = facts.application
    gross = facts.payslip.gross_pay
    existing = sum(t.monthly_payment for t in facts.credit_report.tradelines)
    score = facts.credit_report.credit_score
    apr = apr_for_score(score)
    payment = monthly_payment(app.loan_amount, apr, app.term_months)
    return Metrics(
        gross_monthly_income=round(gross, 2),
        existing_monthly_debt=round(existing, 2),
        proposed_monthly_payment=round(payment, 2),
        apr=apr,
        dti=round((existing + payment) / gross, 4),
        credit_score=score,
    )


def decide(
    facts: CaseFacts,
    cfg: PolicyConfig = DEFAULT_CONFIG,
    unreadable: frozenset[DocType] = frozenset(),
) -> Outcome:
    flags = run_checks(facts, cfg, unreadable)
    metrics = underwrite(facts)
    reasons: list[Reason] = []
    reject = review = False

    if any(f in HARD_FLAGS for f in flags):
        reasons.append(Reason.VERIFICATION_FAILED)
        reject = True
    if any(f not in HARD_FLAGS for f in flags):
        reasons.append(Reason.NEEDS_REVIEW_FLAGS)
        review = True

    if metrics is None:
        reasons.append(Reason.INCOMPLETE_FILE)
        review = True
    else:
        if metrics.credit_score < cfg.min_credit_score:
            reasons.append(Reason.CREDIT_SCORE_TOO_LOW)
            reject = True
        elif metrics.credit_score < cfg.review_credit_score:
            reasons.append(Reason.CREDIT_SCORE_BORDERLINE)
            review = True

        if metrics.gross_monthly_income < cfg.min_gross_monthly_income:
            reasons.append(Reason.INCOME_TOO_LOW)
            reject = True

        if metrics.dti > cfg.max_dti:
            reasons.append(Reason.DTI_TOO_HIGH)
            reject = True
        elif metrics.dti > cfg.review_dti:
            reasons.append(Reason.DTI_BORDERLINE)
            review = True

    decision = (
        Decision.REJECT if reject else Decision.MANUAL_REVIEW if review else Decision.APPROVE
    )
    return Outcome(decision=decision, flags=flags, reasons=reasons, metrics=metrics)
