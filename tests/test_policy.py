import datetime as dt

import pytest

from loanuw import policy
from loanuw.policy import Decision, Flag, Reason
from loanuw.schemas import (
    Application, BankStatementFields, CaseFacts, CreditReportFields, IdFields,
    PayslipFields, Tradeline, Transaction,
)


def make_facts(**over) -> CaseFacts:
    """A small, fully consistent, approvable case that tests tweak."""
    d = dt.date
    app = Application(application_id="T-1", full_name="Maria G. Alvarez", address="12 Oak Street, Dallas, TX 75201",
                      employer="Acme", stated_annual_income=72000, loan_amount=10000, term_months=36,
                      purpose="x", application_date=d(2026, 11, 10))
    facts = CaseFacts(
        application=app,
        id_card=IdFields(full_name="ALVAREZ, MARIA G", dob=d(1990, 1, 1), address="12 OAK ST, DALLAS, TX 75201",
                         id_number="ID-1", issue_date=d(2022, 1, 1), expiry_date=d(2030, 1, 1)),
        payslip=PayslipFields(employer="Acme", employee_name="Maria Alvarez", pay_period_start=d(2026, 10, 1),
                              pay_period_end=d(2026, 10, 31), pay_date=d(2026, 10, 28), gross_pay=6000,
                              total_deductions=1500, net_pay=4500, ytd_gross=60000),
        bank_statement=BankStatementFields(
            bank_name="B", account_holder_name="MARIA ALVAREZ", address="12 OAK STREET, DALLAS, TX 75201",
            account_last4="1234", period_start=d(2026, 8, 1), period_end=d(2026, 10, 31),
            opening_balance=1000.0, closing_balance=10000.0,
            transactions=[Transaction(date=d(2026, 9, 28), description="ACME PAYROLL", amount=4500, balance=5500.0),
                          Transaction(date=d(2026, 10, 28), description="ACME PAYROLL", amount=4500, balance=10000.0)]),
        credit_report=CreditReportFields(full_name="ALVAREZ, MARIA G", report_date=d(2026, 11, 5), credit_score=720,
                                         tradelines=[Tradeline(lender="L", account_type="Auto Loan", balance=5000, monthly_payment=300)]),
    )
    for k, v in over.items():
        setattr(facts, k, v)
    return facts


# ---- normalisation
@pytest.mark.parametrize("a,b", [
    ("Maria G. Alvarez", "ALVAREZ, MARIA G"),
    ("Maria G. Alvarez", "MARIA ALVAREZ"),
    ("MARIA ALVAREZ", "Alvarez, Maria"),
    ("Tom O'Neil Jr.", "O'NEIL, TOM"),
])
def test_names_match_across_formats(a, b):
    assert policy.names_match(a, b)


def test_names_differ():
    assert not policy.names_match("Maria Alvarez", "Maria Alvarado")
    assert not policy.names_match("Maria Alvarez", "Marco Alvarez")


def test_address_abbreviations_and_case():
    assert policy.addresses_match("12 Oak Street, Dallas, TX 75201", "12 OAK ST, DALLAS, TX 75201")
    assert not policy.addresses_match("12 Oak Street, Dallas, TX 75201", "14 Oak Street, Dallas, TX 75201")


# ---- maths
def test_monthly_payment_known_value():
    # $10,000 at 12% APR over 36 months = $332.14 (standard amortisation table)
    assert policy.monthly_payment(10000, 0.12, 36) == pytest.approx(332.14, abs=0.01)


def test_zero_interest_payment():
    assert policy.monthly_payment(1200, 0.0, 12) == 100


@pytest.mark.parametrize("score,apr", [(800, .075), (740, .075), (739, .095), (680, .095), (640, .12), (580, .15), (579, .19)])
def test_apr_tiers(score, apr):
    assert policy.apr_for_score(score) == apr


def test_underwrite_dti():
    m = policy.underwrite(make_facts())
    assert m.apr == 0.095
    expected = (300 + m.proposed_monthly_payment) / 6000
    assert m.dti == pytest.approx(expected, abs=1e-4)


def test_underwrite_needs_payslip_and_credit_report():
    assert policy.underwrite(make_facts(payslip=None)) is None
    assert policy.underwrite(make_facts(credit_report=None)) is None


# ---- decisions
def test_clean_case_is_approved():
    out = policy.decide(make_facts())
    assert out.decision is Decision.APPROVE and out.flags == [] and out.reasons == []


def test_low_credit_rejects():
    f = make_facts()
    f.credit_report.credit_score = 570
    out = policy.decide(f)
    assert out.decision is Decision.REJECT and Reason.CREDIT_SCORE_TOO_LOW in out.reasons


def test_borderline_credit_goes_to_review():
    f = make_facts()
    f.credit_report.credit_score = 600
    assert policy.decide(f).decision is Decision.MANUAL_REVIEW


def test_credit_boundaries():
    f = make_facts()
    f.credit_report.credit_score = 580
    assert policy.decide(f).decision is Decision.MANUAL_REVIEW  # 580 is not "too low"
    f.credit_report.credit_score = 640
    assert policy.decide(f).decision is Decision.APPROVE  # 640 is not "borderline"


def test_high_dti_rejects_and_borderline_reviews():
    f = make_facts()
    f.credit_report.tradelines[0].monthly_payment = 2500  # DTI > 43%
    assert policy.decide(f).decision is Decision.REJECT
    f.credit_report.tradelines[0].monthly_payment = 2000  # DTI ~38.7%: between 36% and 43%
    out = policy.decide(f)
    assert out.decision is Decision.MANUAL_REVIEW and Reason.DTI_BORDERLINE in out.reasons


def test_low_income_rejects():
    f = make_facts()
    f.payslip.gross_pay = 2400
    f.application.stated_annual_income = 28800
    assert Reason.INCOME_TOO_LOW in policy.decide(f).reasons


# ---- verification flags
def test_salary_mismatch_is_hard_flag():
    f = make_facts()
    f.payslip.net_pay = 6000  # bank only ever received 4,500
    out = policy.decide(f)
    assert Flag.SALARY_MISMATCH in out.flags and out.decision is Decision.REJECT


def test_salary_within_tolerance_is_ok():
    f = make_facts()
    f.payslip.net_pay = 4600  # ~2% off
    assert Flag.SALARY_MISMATCH not in policy.decide(f).flags


def test_name_mismatch_is_hard_flag():
    f = make_facts()
    f.payslip.employee_name = "Priya Sharma"
    out = policy.decide(f)
    assert out.flags == [Flag.NAME_MISMATCH] and out.decision is Decision.REJECT


def test_balance_tamper_summary_and_row():
    f = make_facts()
    f.bank_statement.closing_balance = 20000
    assert Flag.BALANCE_INCONSISTENT in policy.run_checks(f)
    g = make_facts()
    g.bank_statement.transactions[0].balance = 9999
    assert Flag.BALANCE_INCONSISTENT in policy.run_checks(g)


def test_expired_id_is_soft_flag():
    f = make_facts()
    f.id_card.expiry_date = dt.date(2026, 11, 1)
    out = policy.decide(f)
    assert out.flags == [Flag.ID_EXPIRED] and out.decision is Decision.MANUAL_REVIEW


def test_id_expiring_on_application_date_is_still_valid():
    f = make_facts()
    f.id_card.expiry_date = f.application.application_date
    assert Flag.ID_EXPIRED not in policy.run_checks(f)


def test_stated_income_mismatch_is_soft_flag():
    f = make_facts()
    f.application.stated_annual_income = 100000
    assert policy.decide(f).decision is Decision.MANUAL_REVIEW


def test_missing_document_goes_to_review():
    out = policy.decide(make_facts(credit_report=None))
    assert out.decision is Decision.MANUAL_REVIEW
    assert Flag.MISSING_DOCUMENT in out.flags and Reason.INCOMPLETE_FILE in out.reasons and out.metrics is None


def test_hard_flag_beats_review():
    f = make_facts(credit_report=None)
    f.payslip.employee_name = "Priya Sharma"
    assert policy.decide(f).decision is Decision.REJECT


def test_no_payroll_deposits_flag():
    f = make_facts()
    for t in f.bank_statement.transactions:
        t.description = "MISC DEPOSIT"
    assert Flag.NO_PAYROLL_DEPOSITS in policy.run_checks(f)


def test_unreadable_document_flag_is_soft_and_distinct_from_missing():
    from loanuw.schemas import DocType
    f = make_facts(credit_report=None)
    out = policy.decide(f, unreadable=frozenset({DocType.CREDIT_REPORT}))
    assert out.flags == [Flag.UNREADABLE_DOCUMENT] and out.decision is Decision.MANUAL_REVIEW
