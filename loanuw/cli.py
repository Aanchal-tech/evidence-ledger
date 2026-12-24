"""Command line interface.

  python -m loanuw run     data/synthetic/cases/APP-0001 --backend fake --truth data/synthetic/ground_truth
  python -m loanuw run-all data/synthetic/cases --backend anthropic --truth data/synthetic/ground_truth --out runs/first
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .extract import LLMExtractor
from .llm import AnthropicClient, FakeLLMClient, OpenAIClient
from .pipeline import CaseResult, process_case
from . import policy
from .agents import run_agent_case
from .storage import save_processed_case


def make_extractor(args, case_id: str) -> LLMExtractor:
    if args.backend == "fake":
        if not args.truth:
            raise SystemExit("--backend fake needs --truth <ground_truth dir> (it replays the correct answers)")
        client = FakeLLMClient.from_ground_truth(Path(args.truth) / f"{case_id}.json")
    elif args.backend == "openai":
        client = OpenAIClient(args.model)
    else:
        client = AnthropicClient(args.backend, args.model)
    return LLMExtractor(client, max_attempts=args.max_attempts)


def _expected(truth_dir: str | None, case_id: str) -> dict | None:
    if not truth_dir:
        return None
    f = Path(truth_dir) / f"{case_id}.json"
    return json.loads(f.read_text())["expected"] if f.exists() else None


def _describe(res: CaseResult) -> str:
    o, m = res.outcome, res.outcome.metrics
    lines = [f"{res.application_id}: {o.decision.value}"]
    if o.flags:
        lines.append("  flags:   " + ", ".join(f.value for f in o.flags))
    if o.reasons:
        lines.append("  reasons: " + ", ".join(r.value for r in o.reasons))
    if m:
        lines.append(f"  credit score {m.credit_score} | income ${m.gross_monthly_income:,.2f}/mo | "
                     f"existing debt ${m.existing_monthly_debt:,.2f}/mo | new payment ${m.proposed_monthly_payment:,.2f} "
                     f"@ {m.apr:.1%} | DTI {m.dti:.1%}")
    for s in res.extraction:
        status = "ok" if s.ok else f"FAILED ({s.error})"
        lines.append(f"  extract {s.doc_type.value:<15} {status}; attempts={s.attempts} "
                     f"tokens={s.input_tokens}+{s.output_tokens} {s.seconds}s")
    return "\n".join(lines)


def cmd_run(args) -> None:
    case_dir = Path(args.case_dir)
    case_id = case_dir.name
    res = _process(case_dir, args, case_id)
    _persist_if_enabled(case_dir, res, args.database_url)
    if args.json:
        print(res.model_dump_json(indent=2))
        return
    print(_describe(res))
    exp = _expected(args.truth, case_id)
    if exp:
        ok = exp["decision"] == res.outcome.decision.value
        print(f"  expected: {exp['decision']}  ->  {'MATCH' if ok else 'MISMATCH'}")


def cmd_run_all(args) -> None:
    cases = sorted(p for p in Path(args.cases_dir).iterdir() if (p / "application.json").exists())
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)

    rows, in_tok, out_tok, secs, failed_docs = [], 0, 0, 0.0, 0
    print(f"{'case':<10}{'decision':<15}{'expected':<15}{'match':<7}flags")
    for case in cases:
        cid = case.name
        exp = _expected(args.truth, cid)
        try:
            res = _process(case, args, cid)
            _persist_if_enabled(case, res, args.database_url)
        except Exception as exc:  # API/network errors: record and continue
            print(f"{cid:<10}ERROR {type(exc).__name__}: {exc}")
            rows.append({"case": cid, "error": str(exc)})
            continue
        got = res.outcome.decision.value
        match = None if not exp else (got == exp["decision"])
        flags_ok = None if not exp else (sorted(f.value for f in res.outcome.flags) == sorted(exp["flags"]))
        print(f"{cid:<10}{got:<15}{(exp or {}).get('decision', '-'):<15}"
              f"{'-' if match is None else ('yes' if match else 'NO'):<7}"
              f"{','.join(f.value for f in res.outcome.flags)}")
        in_tok += res.input_tokens
        out_tok += res.output_tokens
        secs += res.seconds
        failed_docs += sum(1 for s in res.extraction if not s.ok)
        rows.append({"case": cid, "decision": got, "expected": (exp or {}).get("decision"),
                     "match": match, "flags_match": flags_ok})
        if out:
            (out / f"{cid}.json").write_text(res.model_dump_json(indent=2))

    scored = [r for r in rows if r.get("match") is not None]
    print("\n" + "-" * 60)
    print(f"cases run: {len(rows)}  (errors: {sum(1 for r in rows if 'error' in r)})")
    if scored:
        n_ok = sum(r["match"] for r in scored)
        print(f"decision match: {n_ok}/{len(scored)} = {n_ok / len(scored):.1%}")
        print(f"flag-set match: {sum(r['flags_match'] for r in scored)}/{len(scored)}")
        wrong = [r for r in scored if not r["match"]]
        if wrong:
            print("mismatches:", ", ".join(f"{r['case']} ({r['decision']} vs {r['expected']})" for r in wrong))
    print(f"unreadable documents: {failed_docs}")
    print(f"tokens: {in_tok:,} in / {out_tok:,} out | LLM time: {secs:.1f}s")
    if out:
        (out / "summary.json").write_text(json.dumps(
            {"rows": rows, "input_tokens": in_tok, "output_tokens": out_tok, "llm_seconds": secs}, indent=2))
        print(f"results written to {out}/")


def main() -> None:
    ap = argparse.ArgumentParser(prog="loanuw", description="Loan underwriting pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--backend", choices=["anthropic", "openai", "bedrock", "fake"], default="anthropic")
        p.add_argument("--model", help="model id (anthropic default: claude-sonnet-5-5; openai and bedrock require one; or set $LOANUW_MODEL)")
        p.add_argument("--truth", help="ground_truth dir: scores decisions, and feeds --backend fake")
        p.add_argument("--max-attempts", type=int, default=3)
        p.add_argument("--orchestration", choices=["direct", "strands"], default="direct",
                       help="run the four sequential Strands agents (requires AWS Bedrock access)")
        p.add_argument("--database-url", default=None,
                       help="persist case, PDF bytes, extraction and audit data (or set DATABASE_URL)")

    p = sub.add_parser("run", help="process one case folder")
    p.add_argument("case_dir")
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("run-all", help="process every case in a folder")
    p.add_argument("cases_dir")
    p.add_argument("--out", help="write per-case JSON results here")
    common(p)
    p.set_defaults(fn=cmd_run_all)

    args = ap.parse_args()
    args.fn(args)


def _process(case_dir: Path, args, case_id: str) -> CaseResult:
    extractor = make_extractor(args, case_id)
    if args.orchestration == "direct":
        return process_case(case_dir, extractor)
    model = None
    if args.model:
        try:
            from strands.models import BedrockModel
        except ImportError as exc:
            raise SystemExit("Strands orchestration requires strands-agents; install requirements.txt") from exc
        model = BedrockModel(model_id=args.model)
    application, facts, outcome, stats, trace = run_agent_case(case_dir, extractor, policy.DEFAULT_CONFIG, model)
    return CaseResult(application_id=application.application_id, facts=facts, outcome=outcome,
                      extraction=stats, agent_trace=trace)


def _persist_if_enabled(case_dir: Path, result: CaseResult, database_url: str | None) -> None:
    url = database_url or os.environ.get("DATABASE_URL")
    if url:
        save_processed_case(case_dir, result, url)
        print(f"  persisted: {result.application_id} (PENDING_REVIEW)")
