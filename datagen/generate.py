"""Generate the synthetic loan dataset and verify it.

Layout written to --out:
  cases/APP-0001/application.json     what the applicant submitted (pipeline input)
                 id_card.pdf, payslip.pdf, bank_statement.pdf, credit_report.pdf
  ground_truth/APP-0001.json          expected fields, flags, decision (eval only)
  manifest.csv                        one-line summary per case
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import pdfplumber

from loanuw import policy
from loanuw.schemas import CaseFacts, DocType

from .build import SCENARIOS, SCENARIO_BY_NAME, build_case
from .render import money, render_case


def allocate(count: int) -> list[str]:
    """Scenario name per case, proportional to scenario weights (largest remainder)."""
    total_w = sum(s.weight for s in SCENARIOS)
    exact = {s.name: count * s.weight / total_w for s in SCENARIOS}
    alloc = {n: int(v) for n, v in exact.items()}
    leftovers = sorted(exact, key=lambda n: exact[n] - alloc[n], reverse=True)
    for n in leftovers[: count - sum(alloc.values())]:
        alloc[n] += 1
    return [n for n, k in alloc.items() for _ in range(k)]


def generate(out: Path, count: int = 40, seed: int = 42) -> list[dict]:
    if out.exists():
        shutil.rmtree(out)
    (out / "cases").mkdir(parents=True)
    (out / "ground_truth").mkdir()

    names = allocate(count)
    random.Random(seed).shuffle(names)  # mix scenarios so case order leaks nothing

    manifest = []
    for i, name in enumerate(names, start=1):
        built = build_case(seed, i, SCENARIO_BY_NAME[name])
        outcome = policy.decide(built.facts)
        case_dir = out / "cases" / built.application_id
        files = render_case(built, case_dir)
        (case_dir / "application.json").write_text(built.facts.application.model_dump_json(indent=2))

        truth = {
            "application_id": built.application_id,
            "scenario": name,
            "scenario_description": built.scenario.description,
            "documents_present": files,
            "documents_missing": [d.value for d in built.facts.missing_documents()],
            "facts": built.facts.model_dump(mode="json"),
            "expected": outcome.model_dump(mode="json"),
            "render_hints": {k: v for k, v in built.hints.items()},
        }
        (out / "ground_truth" / f"{built.application_id}.json").write_text(json.dumps(truth, indent=2))
        m = outcome.metrics
        manifest.append({
            "application_id": built.application_id, "scenario": name, "decision": outcome.decision.value,
            "flags": "|".join(f.value for f in outcome.flags),
            "reasons": "|".join(r.value for r in outcome.reasons),
            "credit_score": m.credit_score if m else "", "dti": m.dti if m else "",
            "gross_monthly_income": m.gross_monthly_income if m else "",
        })

    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    return manifest


# --------------------------------------------------------------------- verification
def _pdf_text(path: Path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages)


def _expected_strings(doc: DocType, facts: CaseFacts) -> list[str]:
    """Strings that must be readable in the PDF text layer."""
    if doc is DocType.ID_CARD:
        d = facts.id_card
        return [d.full_name, d.address, d.id_number]
    if doc is DocType.PAYSLIP:
        d = facts.payslip
        return [d.employer, d.employee_name,
                money(d.gross_pay), money(d.net_pay)]
    if doc is DocType.BANK_STATEMENT:
        d = facts.bank_statement
        out = [d.bank_name, d.account_holder_name, d.address, d.account_last4, money(d.opening_balance), money(d.closing_balance)]
        out += [f"{t.amount:,.2f}" for t in d.transactions] + [t.description for t in d.transactions]
        return out
    d = facts.credit_report
    return [d.full_name, f"Credit Score: {d.credit_score}"] + [t.lender for t in d.tradelines]


def verify_dataset(root: Path) -> list[str]:
    """Return a list of problems (empty list = dataset is healthy)."""
    problems: list[str] = []
    truth_files = sorted((root / "ground_truth").glob("APP-*.json"))
    if not truth_files:
        return ["no ground truth found"]
    for tf in truth_files:
        truth = json.loads(tf.read_text())
        app_id = truth["application_id"]
        facts = CaseFacts.model_validate(truth["facts"])
        sc = SCENARIO_BY_NAME[truth["scenario"]]

        # 1. labels equal what the policy engine says, and what the scenario intends
        outcome = policy.decide(facts)
        if outcome.model_dump(mode="json") != truth["expected"]:
            problems.append(f"{app_id}: ground truth is stale vs policy")
        if outcome.decision != sc.decision or set(outcome.flags) != set(sc.flags):
            problems.append(f"{app_id}: outcome {outcome.decision.value}/{[f.value for f in outcome.flags]} "
                            f"!= scenario {sc.name}")

        # 2. files on disk match which documents should exist
        case_dir = root / "cases" / app_id
        for doc in DocType:
            exists = (case_dir / f"{doc.value}.pdf").exists()
            should = getattr(facts, doc.value) is not None
            if exists != should:
                problems.append(f"{app_id}: {doc.value}.pdf exists={exists}, expected={should}")
                continue
            if not exists:
                continue
            # 3. printed values are really in the PDF text layer
            text = " ".join(_pdf_text(case_dir / f"{doc.value}.pdf").split())
            for s in _expected_strings(doc, facts):
                if s and s not in text:
                    problems.append(f"{app_id}: {doc.value}.pdf is missing text {s!r}")
    return problems


# --------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic loan-application dataset")
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if not args.verify_only:
        manifest = generate(args.out, args.count, args.seed)
        print(f"Generated {len(manifest)} cases in {args.out}")
        by_decision = Counter(m["decision"] for m in manifest)
        by_scenario = Counter(m["scenario"] for m in manifest)
        print("\nDecisions:", dict(by_decision))
        print("Scenarios:")
        for name, n in sorted(by_scenario.items()):
            print(f"  {name:<24}{n}")
    problems = verify_dataset(args.out)
    if problems:
        print(f"\nVERIFY FAILED ({len(problems)} problems)")
        for p in problems[:20]:
            print(" -", p)
        raise SystemExit(1)
    print("\nVerify OK: labels match policy, files match documents, printed values are in the PDF text layer.")


if __name__ == "__main__":
    main()
