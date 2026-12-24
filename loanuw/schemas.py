"""Data contracts for the loan underwriting pipeline.

These models are the single source of truth for what a document *means*.
- The synthetic data generator uses them to write ground truth.
- The extraction step (week 1) will validate the LLM's JSON against them.
- The policy engine (loanuw.policy) consumes them to make decisions.

Conventions
- Dates are real `date` objects (ISO strings in JSON).
- Money is a float in dollars, rounded to cents.
- Names and addresses hold the text exactly as printed on the document.
  Normalisation (case, "LAST, FIRST" order, abbreviations) is the policy
  engine's job, not the extractor's.
"""
from __future__ import annotations

import datetime as dt
from enum import Enum

from pydantic import BaseModel, Field


class DocType(str, Enum):
    ID_CARD = "id_card"
    PAYSLIP = "payslip"
    BANK_STATEMENT = "bank_statement"
    CREDIT_REPORT = "credit_report"


class Application(BaseModel):
    """What the applicant typed into the loan form."""

    application_id: str
    full_name: str
    address: str
    employer: str
    stated_annual_income: float
    loan_amount: float
    term_months: int
    purpose: str
    application_date: dt.date


class IdFields(BaseModel):
    full_name: str
    dob: dt.date
    address: str
    id_number: str
    issue_date: dt.date
    expiry_date: dt.date


class PayslipFields(BaseModel):
    employer: str
    employee_name: str
    pay_period_start: dt.date
    pay_period_end: dt.date
    pay_date: dt.date
    gross_pay: float
    total_deductions: float
    net_pay: float
    ytd_gross: float


class Transaction(BaseModel):
    date: dt.date
    description: str
    amount: float  # positive = deposit, negative = withdrawal
    balance: float  # running balance printed after this transaction


class BankStatementFields(BaseModel):
    bank_name: str
    account_holder_name: str
    address: str
    account_last4: str
    period_start: dt.date
    period_end: dt.date
    opening_balance: float
    closing_balance: float
    transactions: list[Transaction]


class Tradeline(BaseModel):
    lender: str
    account_type: str
    balance: float
    monthly_payment: float


class CreditReportFields(BaseModel):
    full_name: str
    report_date: dt.date
    credit_score: int = Field(ge=300, le=850)
    tradelines: list[Tradeline]


class CaseFacts(BaseModel):
    """Everything known about one case. A missing document is None."""

    application: Application
    id_card: IdFields | None = None
    payslip: PayslipFields | None = None
    bank_statement: BankStatementFields | None = None
    credit_report: CreditReportFields | None = None

    def missing_documents(self) -> list[DocType]:
        return [d for d in DocType if getattr(self, d.value) is None]
