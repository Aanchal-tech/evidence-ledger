import json
import shutil
from pathlib import Path

import pytest

from loanuw.extract import LLMExtractor
from loanuw.llm import FakeLLMClient
from loanuw.pipeline import process_case
from loanuw.policy import Decision, Flag
from loanuw.schemas import DocType

ROOT = Path(__file__).resolve().parents[1] / "data" / "synthetic"
CASES = sorted((ROOT / "cases").iterdir())


def run(case: Path, **override):
    truth = ROOT / "ground_truth" / f"{case.name}.json"
    client = FakeLLMClient.from_ground_truth(truth)
    for doc, text in override.items():
        client.responses[DocType(doc)] = [text]
    return process_case(case, LLMExtractor(client, max_attempts=2))


@pytest.mark.parametrize("case", CASES, ids=lambda p: p.name)
def test_every_case_reproduces_its_ground_truth_outcome(case):
    """With a perfect extractor, the pipeline must reproduce every label: PDFs -> text -> JSON -> policy."""
    expected = json.loads((ROOT / "ground_truth" / f"{case.name}.json").read_text())["expected"]
    res = run(case)
    assert res.outcome.model_dump(mode="json") == expected
    assert all(s.ok for s in res.extraction)


def test_unreadable_document_goes_to_manual_review(tmp_path):
    case = next(c for c in CASES if json.loads((ROOT / "ground_truth" / f"{c.name}.json").read_text())["scenario"] == "clean_approve")
    res = run(case, credit_report="not json at all")
    assert res.outcome.decision is Decision.MANUAL_REVIEW
    assert Flag.UNREADABLE_DOCUMENT in res.outcome.flags and Flag.MISSING_DOCUMENT not in res.outcome.flags
    assert res.outcome.metrics is None


def test_missing_file_is_missing_not_unreadable():
    case = next(c for c in CASES if "missing_document" == json.loads((ROOT / "ground_truth" / f"{c.name}.json").read_text())["scenario"])
    res = run(case)
    assert Flag.MISSING_DOCUMENT in res.outcome.flags and Flag.UNREADABLE_DOCUMENT not in res.outcome.flags


def test_a_misreading_llm_can_change_the_decision_which_is_what_evaluation_will_measure():
    """If the model misreads the credit score, the decision changes: extraction errors are decision errors."""
    case = next(c for c in CASES if json.loads((ROOT / "ground_truth" / f"{c.name}.json").read_text())["scenario"] == "clean_approve")
    truth = json.loads((ROOT / "ground_truth" / f"{case.name}.json").read_text())["facts"]["credit_report"]
    truth["credit_score"] = 540
    res = run(case, credit_report=json.dumps(truth))
    assert res.outcome.decision is Decision.REJECT


def test_tampered_statement_is_detected_when_transcribed_faithfully():
    """The tampered balance is in the PDF; a faithful transcription carries it into the facts, where policy catches it.
    (Whether a real model transcribes faithfully is what the live evaluation measures.)"""
    case = next(c for c in CASES if json.loads((ROOT / "ground_truth" / f"{c.name}.json").read_text())["scenario"] == "fraud_balance_tamper")
    res = run(case)
    assert Flag.BALANCE_INCONSISTENT in res.outcome.flags


def test_result_is_json_serialisable_and_totals_work():
    res = run(CASES[0])
    data = json.loads(res.model_dump_json())
    assert data["application_id"] == CASES[0].name
    assert res.input_tokens > 0 and res.output_tokens > 0
