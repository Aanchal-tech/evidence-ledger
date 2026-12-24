"""Scenarios and the case builder.

Every case starts as a *consistent* application (documents agree with each other
and with the form). A scenario then either keeps it clean, tunes it to a
borderline risk profile, or applies one deliberate defect.

Labels are not guessed: after building, the case is run through
`loanuw.policy.decide` and must produce exactly the decision and flags the
scenario intends. If it does not, the case is re-sampled.
"""
from __future__ import annotations

import calendar
import datetime as dt
import random
from dataclasses import dataclass, field

from loanuw import policy
from loanuw.policy import Decision, Flag
from loanuw.schemas import (
    Application, BankStatementFields, CaseFacts, CreditReportFields, DocType,
    IdFields, PayslipFields, Tradeline, Transaction,
)

from . import people
from .people import Person


@dataclass(frozen=True)
class Scenario:
    name: str
    weight: int  # number of cases when generating 40
    decision: Decision
    flags: frozenset
    description: str
    income: tuple = (3800, 12000)  # gross monthly
    score: tuple = (660, 820)
    dti: tuple = (0.08, 0.33)  # target DTI incl. the new loan
    loan: tuple = (3000, 25000)
    mutation: str | None = None


F = frozenset
SCENARIOS: list[Scenario] = [
    Scenario("clean_approve", 10, Decision.APPROVE, F(), "Consistent documents, healthy profile"),
    Scenario("clean_reject_dti", 3, Decision.REJECT, F(), "Debt-to-income above 43%",
             income=(3500, 10000), dti=(0.46, 0.62)),
    Scenario("clean_reject_credit", 3, Decision.REJECT, F(), "Credit score below 580",
             income=(3500, 10000), score=(480, 575), dti=(0.10, 0.30)),
    Scenario("clean_reject_income", 2, Decision.REJECT, F(), "Gross monthly income below $2,500",
             income=(1800, 2450), dti=(0.12, 0.30), loan=(1500, 6000)),
    Scenario("borderline_dti", 3, Decision.MANUAL_REVIEW, F(), "DTI between 36% and 43%",
             income=(3800, 11000), score=(680, 800), dti=(0.375, 0.425)),
    Scenario("borderline_credit", 2, Decision.MANUAL_REVIEW, F(), "Credit score 580-639",
             score=(590, 635), dti=(0.10, 0.30)),
    Scenario("fraud_salary_mismatch", 3, Decision.REJECT, F({Flag.SALARY_MISMATCH}),
             "Payslip pay inflated 25-60% vs. bank payroll deposits", mutation="inflate_payslip"),
    Scenario("fraud_name_mismatch", 3, Decision.REJECT, F({Flag.NAME_MISMATCH}),
             "One document belongs to a different person", mutation="swap_name"),
    Scenario("fraud_balance_tamper", 3, Decision.REJECT, F({Flag.BALANCE_INCONSISTENT}),
             "Bank statement balance edited; arithmetic does not reconcile", mutation="tamper_balance"),
    Scenario("soft_id_expired", 2, Decision.MANUAL_REVIEW, F({Flag.ID_EXPIRED}),
             "ID expired before the application date", mutation="expire_id"),
    Scenario("soft_address_mismatch", 2, Decision.MANUAL_REVIEW, F({Flag.ADDRESS_MISMATCH}),
             "Address on ID differs from the application", mutation="move_id_address"),
    Scenario("soft_stated_income", 2, Decision.MANUAL_REVIEW, F({Flag.STATED_INCOME_MISMATCH}),
             "Income on the form is 22-50% above the payslip", mutation="overstate_income"),
    Scenario("missing_document", 2, Decision.MANUAL_REVIEW, F({Flag.MISSING_DOCUMENT}),
             "One required document was not uploaded", mutation="drop_document"),
]
SCENARIO_BY_NAME = {s.name: s for s in SCENARIOS}


@dataclass
class BuiltCase:
    application_id: str
    scenario: Scenario
    facts: CaseFacts
    hints: dict = field(default_factory=dict)  # per-document render styles
    deductions: dict = field(default_factory=dict)  # payslip line items for rendering


# ---------------------------------------------------------------- helpers
def _cents(x: float) -> int:
    return int(round(x * 100))


def _add_months(d: dt.date, n: int) -> dt.date:
    idx = d.year * 12 + (d.month - 1) + n
    return dt.date(idx // 12, idx % 12 + 1, 1)


def _pick_profile(rng: random.Random, sc: Scenario) -> dict:
    """Sample income / loan / existing debt so that DTI lands in the scenario's range."""
    for _ in range(500):
        income = round(rng.uniform(*sc.income) / 25) * 25
        score = rng.randint(*sc.score)
        loan = max(500, round(rng.uniform(*sc.loan) / 500) * 500)
        term = rng.choice([24, 36, 48, 60])
        payment = policy.monthly_payment(loan, policy.apr_for_score(score), term)
        existing = rng.uniform(*sc.dti) * income - payment
        if existing >= 0:
            return dict(income=float(income), score=score, loan=float(loan), term=term, existing=existing)
    raise RuntimeError(f"could not sample a profile for {sc.name}")


def _make_tradelines(rng: random.Random, existing: float) -> list[Tradeline]:
    k = min(rng.randint(1, 4), int(existing // 50))
    if k == 0:
        return []
    weights = [rng.uniform(0.5, 1.5) for _ in range(k)]
    total_w = sum(weights)
    payments = [max(25, round(existing * w / total_w)) for w in weights]
    kinds = rng.sample(list(people.LENDERS), k) if k <= 4 else list(people.LENDERS)
    mult = {"Credit Card": (20, 40), "Auto Loan": (15, 45), "Student Loan": (40, 120), "Personal Loan": (10, 30)}
    lines = []
    for kind, pay in zip(kinds, payments):
        lo, hi = mult[kind]
        lines.append(Tradeline(
            lender=rng.choice(people.LENDERS[kind]), account_type=kind,
            balance=round(pay * rng.uniform(lo, hi), 2), monthly_payment=float(pay),
        ))
    return lines


def _pay_breakdown(rng: random.Random, gross: float) -> dict:
    annual = gross * 12
    fed_rate = min(0.22, max(0.07, 0.07 + (annual - 25000) / 600000))
    items = {
        "Federal Income Tax": round(gross * fed_rate, 2),
        "Social Security": round(gross * 0.062, 2),
        "Medicare": round(gross * 0.0145, 2),
        "Health Insurance": float(rng.randint(80, 320)),
    }
    k401 = rng.choice([0, 0.03, 0.05, 0.06])
    if k401:
        items["401(k) Contribution"] = round(gross * k401, 2)
    return items


def _build_bank(rng, person, employer, net_pay, rent, tradelines, months, bank_name, address_style) -> BankStatementFields:
    payroll_style = rng.randint(0, 1)
    employer_u = employer.upper()
    payroll_desc = f"{employer_u} PAYROLL" if payroll_style == 0 else f"DIRECT DEP {employer_u}"
    landlord = rng.choice(people.LANDLORDS)
    net_c = _cents(net_pay)
    entries: list[tuple[dt.date, str, int]] = []
    for first_of_month in months:
        y, m = first_of_month.year, first_of_month.month
        entries.append((dt.date(y, m, 1), f"RENT {landlord}", -_cents(rent)))
        entries.append((dt.date(y, m, 28), payroll_desc, net_c))
        fixed = _cents(rent)
        for desc, lo, hi, lo_d, hi_d in [
            ("NORTHGRID ELECTRIC", 9000, 22000, 5, 12),
            ("PRAIRIE FIBER INTERNET", 5500, 8500, 8, 15),
            ("CLEARSIGNAL WIRELESS", 4500, 9500, 10, 18),
        ]:
            amt = rng.randint(lo, hi)
            fixed += amt
            entries.append((dt.date(y, m, rng.randint(lo_d, hi_d)), desc, -amt))
        for t in tradelines:
            amt = _cents(t.monthly_payment)
            fixed += amt
            entries.append((dt.date(y, m, rng.randint(2, 20)), f"{t.lender.upper()} PMT", -amt))
        budget = max(15000, int(net_c * 0.9) - fixed)
        raw = []
        for desc_pool, n, lo, hi in [
            (["GREENFIELD MARKET", "FRESHWAY FOODS", "CORNER BASKET GROCERY"], rng.randint(3, 5), 4000, 16000),
            (["BLUE HERON CAFE", "SMOKEHOUSE 17", "LANTERN NOODLE BAR"], rng.randint(2, 5), 1200, 7000),
            (["PIONEER FUEL", "ROADRUNNER GAS"], rng.randint(2, 4), 3000, 6500),
            (["STREAMBOX SUBSCRIPTION", "CLOUDTUNES MUSIC"], rng.randint(1, 2), 800, 2000),
        ]:
            for _ in range(n):
                raw.append((rng.choice(desc_pool), rng.randint(lo, hi), rng.randint(2, 27)))
        scale = min(1.0, budget / sum(r[1] for r in raw))
        for desc, amt, day in raw:
            entries.append((dt.date(y, m, day), desc, -max(500, int(amt * scale))))
        if rng.random() < 0.5:
            entries.append((dt.date(y, m, rng.randint(12, 26)), "TRANSFER TO SAVINGS", -rng.randint(10000, 40000)))

    entries.sort(key=lambda e: e[0])  # stable: keeps insertion order within a day
    cumulative, lowest = 0, 0
    for _, _, amt in entries:
        cumulative += amt
        lowest = min(lowest, cumulative)
    opening_c = max(rng.randint(80000, 900000), -lowest + 15000)

    txs, running = [], opening_c
    for d, desc, amt in entries:
        running += amt
        txs.append(Transaction(date=d, description=desc, amount=amt / 100, balance=running / 100))
    last_month = months[-1]
    return BankStatementFields(
        bank_name=bank_name,
        account_holder_name="",  # filled by caller (name style)
        address=people.format_address(person.address, address_style),
        account_last4=f"{rng.randint(0, 9999):04d}",
        period_start=months[0],
        period_end=dt.date(last_month.year, last_month.month, calendar.monthrange(last_month.year, last_month.month)[1]),
        opening_balance=opening_c / 100,
        closing_balance=running / 100,
        transactions=txs,
    )


# ---------------------------------------------------------------- builder
def build_case(seed: int, index: int, sc: Scenario) -> BuiltCase:
    for attempt in range(60):
        rng = random.Random(f"{seed}-{index}-{attempt}")
        built = _build_once(rng, index, sc)
        outcome = policy.decide(built.facts)
        if outcome.decision == sc.decision and set(outcome.flags) == set(sc.flags):
            return built
    raise RuntimeError(f"scenario {sc.name} (case {index}) never matched its intended label")


def _build_once(rng: random.Random, index: int, sc: Scenario) -> BuiltCase:
    app_id = f"APP-{index:04d}"
    person = people.make_person(rng)
    prof = _pick_profile(rng, sc)
    app_date = dt.date(2026, 10, 5) + dt.timedelta(days=rng.randint(0, 74))
    employer = rng.choice(people.EMPLOYERS)
    gross = prof["income"]
    deductions = _pay_breakdown(rng, gross)
    total_ded = round(sum(deductions.values()), 2)
    net = round(gross - total_ded, 2)

    first_of_app_month = dt.date(app_date.year, app_date.month, 1)
    months = [_add_months(first_of_app_month, -n) for n in (3, 2, 1)]
    pay_month = months[-1]
    tradelines = _make_tradelines(rng, prof["existing"])

    hints = {
        DocType.ID_CARD.value: {"name_style": rng.choice(["caps_comma", "caps"]),
                                "address_style": rng.choice(["full", "abbr"]),
                                "date_fmt": rng.choice(people.DATE_FORMATS)},
        DocType.PAYSLIP.value: {"name_style": rng.choice(["form", "plain_no_mid"]),
                                "template": rng.choice(["A", "B"]),
                                "date_fmt": rng.choice(people.DATE_FORMATS)},
        DocType.BANK_STATEMENT.value: {"name_style": rng.choice(["caps", "caps_no_mid"]),
                                       "address_style": rng.choice(["upper", "upper_abbr"]),
                                       "date_fmt": rng.choice(["%m/%d/%Y", "%d %b %Y"])},
        DocType.CREDIT_REPORT.value: {"name_style": rng.choice(["caps_comma", "caps_no_mid"]),
                                      "date_fmt": rng.choice(people.DATE_FORMATS)},
    }

    expiry = app_date + dt.timedelta(days=rng.randint(90, 2000))
    id_card = IdFields(
        full_name=people.format_name(person, hints["id_card"]["name_style"]),
        dob=person.dob,
        address=people.format_address(person.address, hints["id_card"]["address_style"]),
        id_number=f"ID-{rng.randint(10_000_000, 99_999_999)}",
        issue_date=expiry - dt.timedelta(days=rng.randint(365 * 4, 365 * 8)),
        expiry_date=expiry,
    )
    payslip = PayslipFields(
        employer=employer,
        employee_name=people.format_name(person, hints["payslip"]["name_style"]),
        pay_period_start=pay_month,
        pay_period_end=dt.date(pay_month.year, pay_month.month, calendar.monthrange(pay_month.year, pay_month.month)[1]),
        pay_date=dt.date(pay_month.year, pay_month.month, 28),
        gross_pay=gross, total_deductions=total_ded, net_pay=net,
        ytd_gross=round(gross * pay_month.month, 2),
    )
    bank = _build_bank(
        rng, person, employer, net, rent=round(gross * rng.uniform(0.18, 0.28), 2),
        tradelines=tradelines, months=months, bank_name=rng.choice(people.BANKS),
        address_style=hints["bank_statement"]["address_style"],
    )
    bank.account_holder_name = people.format_name(person, hints["bank_statement"]["name_style"])
    credit = CreditReportFields(
        full_name=people.format_name(person, hints["credit_report"]["name_style"]),
        report_date=app_date - dt.timedelta(days=rng.randint(1, 10)),
        credit_score=prof["score"], tradelines=tradelines,
    )
    application = Application(
        application_id=app_id, full_name=people.format_name(person, "form"), address=person.address,
        employer=employer, stated_annual_income=round(gross * 12, 2), loan_amount=prof["loan"],
        term_months=prof["term"], purpose=rng.choice(people.PURPOSES), application_date=app_date,
    )
    facts = CaseFacts(application=application, id_card=id_card, payslip=payslip,
                      bank_statement=bank, credit_report=credit)

    _apply_mutation(rng, sc.mutation, facts, person, hints, deductions, app_date)
    return BuiltCase(app_id, sc, facts, hints, deductions)


# ---------------------------------------------------------------- defects
def _apply_mutation(rng, mutation, facts: CaseFacts, person: Person, hints, deductions, app_date) -> None:
    if mutation is None:
        return
    if mutation == "inflate_payslip":
        f = rng.uniform(1.25, 1.6)
        p = facts.payslip
        p.gross_pay = round(p.gross_pay * f, 2)
        p.net_pay = round(p.net_pay * f, 2)
        p.total_deductions = round(p.gross_pay - p.net_pay, 2)
        p.ytd_gross = round(p.ytd_gross * f, 2)
        for k in deductions:  # keep the printed line items summing to the new total
            deductions[k] = round(deductions[k] * f, 2)
        deductions["Federal Income Tax"] = round(
            deductions["Federal Income Tax"] + (p.total_deductions - sum(deductions.values())), 2)
        facts.application.stated_annual_income = round(p.gross_pay * 12, 2)  # the lie is consistent
    elif mutation == "swap_name":
        other = people.make_person(rng, avoid=person)
        doc = rng.choice([d for d in DocType])
        style = hints[doc.value]["name_style"]
        name = people.format_name(other, style)
        if doc is DocType.ID_CARD:
            facts.id_card.full_name = name
        elif doc is DocType.PAYSLIP:
            facts.payslip.employee_name = name
        elif doc is DocType.BANK_STATEMENT:
            facts.bank_statement.account_holder_name = name
        else:
            facts.credit_report.full_name = name
        hints["tampered_document"] = doc.value
    elif mutation == "tamper_balance":
        bs = facts.bank_statement
        delta = round(rng.uniform(3000, 15000), 2)
        if rng.random() < 0.5:
            bs.closing_balance = round(bs.closing_balance + delta, 2)  # edit the summary box
            hints["tamper"] = "closing_balance"
        else:
            i = rng.randint(len(bs.transactions) // 4, 3 * len(bs.transactions) // 4)
            bs.transactions[i].balance = round(bs.transactions[i].balance + delta, 2)  # edit one row
            hints["tamper"] = f"row_{i}"
    elif mutation == "expire_id":
        facts.id_card.expiry_date = app_date - dt.timedelta(days=rng.randint(10, 400))
        facts.id_card.issue_date = facts.id_card.expiry_date - dt.timedelta(days=365 * 8)
    elif mutation == "move_id_address":
        street, city, zip_code = people.make_address(rng)
        new_addr = f"{street}, {city}, TX {zip_code}"
        facts.id_card.address = people.format_address(new_addr, hints["id_card"]["address_style"])
    elif mutation == "overstate_income":
        facts.application.stated_annual_income = round(facts.payslip.gross_pay * 12 * rng.uniform(1.22, 1.5), 2)
    elif mutation == "drop_document":
        doc = rng.choice([d for d in DocType])
        setattr(facts, doc.value, None)
        hints["missing_document"] = doc.value
    else:
        raise ValueError(mutation)
