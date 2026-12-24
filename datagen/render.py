"""Render CaseFacts as realistic-looking, text-based PDFs (reportlab).

These PDFs have a real text layer, so `pdfplumber` can read them. Scanned or
photographed variants (for OCR testing) are a later improvement.
Every page carries a "SYNTHETIC DOCUMENT" footer.
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from loanuw.schemas import CaseFacts, DocType

from .build import BuiltCase
from .people import format_date

STYLES = getSampleStyleSheet()
SMALL = ParagraphStyle("small", parent=STYLES["Normal"], fontSize=8, leading=10)
NORMAL = ParagraphStyle("normal", parent=STYLES["Normal"], fontSize=10, leading=13)
H1 = ParagraphStyle("h1", parent=STYLES["Title"], fontSize=18, leading=22, alignment=0)
H2 = ParagraphStyle("h2", parent=STYLES["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
FOOTER = "SYNTHETIC DOCUMENT - generated for software testing - not a real record"


def money(x: float, symbol: bool = True) -> str:
    s = f"{x:,.2f}"
    return f"${s}" if symbol else s


def _footer(c: canvas.Canvas, doc) -> None:
    c.saveState()
    c.setFont("Helvetica", 7)
    c.setFillGray(0.45)
    c.drawCentredString(letter[0] / 2, 22, FOOTER)
    c.restoreState()


def _doc(path: Path) -> SimpleDocTemplate:
    return SimpleDocTemplate(str(path), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                             topMargin=0.8 * inch, bottomMargin=0.8 * inch, invariant=1)


GRID = TableStyle([
    ("FONTSIZE", (0, 0), (-1, -1), 9),
    ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF1F5")),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
])


# ------------------------------------------------------------------ ID card
def render_id(facts: CaseFacts, hints: dict, path: Path) -> None:
    idc, fmt = facts.id_card, hints["date_fmt"]
    c = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    w, h = letter
    x0, y0, cw, ch = 1.0 * inch, h - 4.6 * inch, w - 2.0 * inch, 3.4 * inch
    c.setFillColor(colors.HexColor("#E8F0F8"))
    c.roundRect(x0, y0, cw, ch, 10, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#1F3A5F"))
    c.rect(x0, y0 + ch - 0.55 * inch, cw, 0.55 * inch, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(x0 + 14, y0 + ch - 0.35 * inch, "IDENTITY CARD  -  STATE OF EXAMPLE")
    c.setFont("Helvetica", 8)
    c.drawRightString(x0 + cw - 14, y0 + ch - 0.35 * inch, "SPECIMEN - SYNTHETIC DATA")
    c.setFillColor(colors.black)
    rows = [
        ("Name", idc.full_name), ("DOB", format_date(idc.dob, fmt)), ("Address", idc.address),
        ("ID No.", idc.id_number), ("Issued", format_date(idc.issue_date, fmt)),
        ("Expires", format_date(idc.expiry_date, fmt)),
    ]
    y = y0 + ch - 0.95 * inch
    for label, value in rows:
        c.setFont("Helvetica", 8)
        c.setFillGray(0.35)
        c.drawString(x0 + 14, y, label.upper())
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(x0 + 1.1 * inch, y, value)
        y -= 0.38 * inch
    c.setFillColor(colors.lightgrey)
    c.rect(x0 + cw - 1.3 * inch, y0 + 0.25 * inch, 1.0 * inch, 1.2 * inch, fill=1, stroke=0)
    c.setFillGray(0.5)
    c.setFont("Helvetica", 7)
    c.drawCentredString(x0 + cw - 0.8 * inch, y0 + 0.8 * inch, "PHOTO")
    c.setFont("Helvetica", 7)
    c.drawCentredString(w / 2, 22, FOOTER)
    c.save()


# ------------------------------------------------------------------ payslip
def render_payslip(facts: CaseFacts, hints: dict, deductions: dict, path: Path) -> None:
    p, fmt = facts.payslip, hints["date_fmt"]
    story = []
    if hints["template"] == "A":
        story += [Paragraph(p.employer, H1), Paragraph("EARNINGS STATEMENT", H2)]
        info = [
            ["Employee", p.employee_name, "Pay Period", f"{format_date(p.pay_period_start, fmt)} - {format_date(p.pay_period_end, fmt)}"],
            ["Pay Frequency", "Monthly", "Pay Date", format_date(p.pay_date, fmt)],
        ]
        story.append(Table(info, colWidths=[1.1 * inch, 2.2 * inch, 1.0 * inch, 2.4 * inch],
                           style=TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                                             ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold")])))
        story.append(Spacer(1, 12))
        rows = [["Description", "Current", "Year to Date"], ["Gross Pay", money(p.gross_pay), money(p.ytd_gross)]]
        story.append(Table(rows, colWidths=[3.0 * inch, 1.8 * inch, 1.9 * inch], style=GRID))
        story.append(Spacer(1, 10))
        rows = [["Deductions", "Current"]] + [[k, money(v)] for k, v in deductions.items()]
        rows.append(["Total Deductions", money(p.total_deductions)])
        story.append(Table(rows, colWidths=[3.0 * inch, 1.8 * inch], style=GRID))
        story.append(Spacer(1, 12))
        story.append(Table([["Net Pay", money(p.net_pay)]], colWidths=[3.0 * inch, 1.8 * inch],
                           style=TableStyle([("FONTSIZE", (0, 0), (-1, -1), 12), ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                                             ("BOX", (0, 0), (-1, -1), 1, colors.black)])))
    else:
        story += [Paragraph(p.employer, H1), Paragraph("PAY ADVICE", H2)]
        story.append(Paragraph(f"<b>Employee:</b> {p.employee_name}", NORMAL))
        story.append(Paragraph(f"<b>Period:</b> {format_date(p.pay_period_start, fmt)} to {format_date(p.pay_period_end, fmt)}"
                               f" &nbsp;&nbsp; <b>Paid on:</b> {format_date(p.pay_date, fmt)}", NORMAL))
        story.append(Spacer(1, 10))
        rows = [["Earnings", "This Period", "YTD"], ["Total Earnings", money(p.gross_pay), money(p.ytd_gross)]]
        story.append(Table(rows, colWidths=[3.0 * inch, 1.8 * inch, 1.9 * inch], style=GRID))
        story.append(Spacer(1, 8))
        rows = [["Withholdings & Benefits", "Amount"]] + [[k, money(-v)] for k, v in deductions.items()]
        rows.append(["Total Withheld", money(-p.total_deductions)])
        story.append(Table(rows, colWidths=[3.0 * inch, 1.8 * inch], style=GRID))
        story.append(Spacer(1, 12))
        story.append(Paragraph(f"<b>TAKE-HOME PAY: {money(p.net_pay)}</b>", ParagraphStyle("big", parent=NORMAL, fontSize=13, leading=16)))
    _doc(path).build(story, onFirstPage=_footer, onLaterPages=_footer)


# ------------------------------------------------------------------ bank statement
def render_bank(facts: CaseFacts, hints: dict, path: Path) -> None:
    b, fmt = facts.bank_statement, hints["date_fmt"]
    deposits = round(sum(t.amount for t in b.transactions if t.amount > 0), 2)
    withdrawals = round(-sum(t.amount for t in b.transactions if t.amount < 0), 2)
    story = [
        Paragraph(b.bank_name, H1), Paragraph("ACCOUNT STATEMENT - CHECKING", H2),
        Paragraph(f"<b>Account holder:</b> {b.account_holder_name}", NORMAL),
        Paragraph(f"<b>Mailing address:</b> {b.address}", NORMAL),
        Paragraph(f"<b>Account number:</b> ending in {b.account_last4}", NORMAL),
        Paragraph(f"<b>Statement period:</b> {format_date(b.period_start, fmt)} - {format_date(b.period_end, fmt)}", NORMAL),
        Spacer(1, 10),
        Table([["Opening Balance", "Total Deposits", "Total Withdrawals", "Closing Balance"],
               [money(b.opening_balance), money(deposits), money(withdrawals), money(b.closing_balance)]],
              colWidths=[1.65 * inch] * 4, style=GRID),
        Spacer(1, 12),
    ]
    rows = [["Date", "Description", "Amount", "Balance"]]
    rows += [[format_date(t.date, fmt), t.description, money(t.amount, symbol=False), money(t.balance, symbol=False)]
             for t in b.transactions]
    story.append(Table(rows, colWidths=[1.0 * inch, 3.3 * inch, 1.1 * inch, 1.2 * inch], repeatRows=1,
                       style=TableStyle(list(GRID.getCommands()) + [("ALIGN", (2, 0), (3, -1), "RIGHT")])))
    _doc(path).build(story, onFirstPage=_footer, onLaterPages=_footer)


# ------------------------------------------------------------------ credit report
def render_credit(facts: CaseFacts, hints: dict, path: Path) -> None:
    r, fmt = facts.credit_report, hints["date_fmt"]
    total = round(sum(t.monthly_payment for t in r.tradelines), 2)
    story = [
        Paragraph("MERIDIAN CREDIT BUREAU", H1), Paragraph("CONSUMER CREDIT REPORT", H2),
        Paragraph(f"<b>Consumer:</b> {r.full_name}", NORMAL),
        Paragraph(f"<b>Report date:</b> {format_date(r.report_date, fmt)}", NORMAL),
        Spacer(1, 10),
        Paragraph(f"<b>Credit Score: {r.credit_score}</b> &nbsp; (range 300 - 850)",
                  ParagraphStyle("score", parent=NORMAL, fontSize=15, leading=20)),
        Spacer(1, 10), Paragraph("Open Accounts", H2),
    ]
    if r.tradelines:
        rows = [["Creditor", "Type", "Balance", "Monthly Payment"]]
        rows += [[t.lender, t.account_type, money(t.balance), money(t.monthly_payment)] for t in r.tradelines]
        story.append(Table(rows, colWidths=[2.3 * inch, 1.3 * inch, 1.4 * inch, 1.6 * inch], style=GRID))
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"<b>Total monthly payments:</b> {money(total)}", NORMAL))
    else:
        story.append(Paragraph("No open tradeline accounts reported.", NORMAL))
    _doc(path).build(story, onFirstPage=_footer, onLaterPages=_footer)


# ------------------------------------------------------------------ entry point
def render_case(built: BuiltCase, out_dir: Path) -> list[str]:
    """Write one PDF per present document. Returns the file names written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    f, h = built.facts, built.hints
    written = []
    jobs = [
        (DocType.ID_CARD, lambda p: render_id(f, h["id_card"], p)),
        (DocType.PAYSLIP, lambda p: render_payslip(f, h["payslip"], built.deductions, p)),
        (DocType.BANK_STATEMENT, lambda p: render_bank(f, h["bank_statement"], p)),
        (DocType.CREDIT_REPORT, lambda p: render_credit(f, h["credit_report"], p)),
    ]
    for doc, fn in jobs:
        if getattr(f, doc.value) is None:
            continue
        name = f"{doc.value}.pdf"
        fn(out_dir / name)
        written.append(name)
    return written
