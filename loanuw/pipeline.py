"""Run one case end to end:  PDFs -> extract -> validate -> policy.decide."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from . import policy
from .extract import ExtractionStats, LLMExtractor, read_pdf_text
from .schemas import Application, CaseFacts, DocType


class CaseResult(BaseModel):
    application_id: str
    facts: CaseFacts
    outcome: policy.Outcome
    extraction: list[ExtractionStats]
    agent_trace: list[dict[str, str]] = Field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.extraction)

    @property
    def output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.extraction)

    @property
    def seconds(self) -> float:
        return round(sum(s.seconds for s in self.extraction), 3)


def process_case(case_dir: Path, extractor: LLMExtractor, cfg: policy.PolicyConfig = policy.DEFAULT_CONFIG) -> CaseResult:
    case_dir = Path(case_dir)
    application = Application.model_validate_json((case_dir / "application.json").read_text())

    found, stats, unreadable = {}, [], set()
    for doc in DocType:
        path = case_dir / f"{doc.value}.pdf"
        if not path.exists():
            continue  # never uploaded -> MISSING_DOCUMENT
        fields, st = extractor.extract(doc, read_pdf_text(path))
        stats.append(st)
        if fields is None:
            unreadable.add(doc)  # uploaded but unusable -> UNREADABLE_DOCUMENT
        else:
            found[doc.value] = fields

    facts = CaseFacts(application=application, **found)
    outcome = policy.decide(facts, cfg, unreadable=frozenset(unreadable))
    return CaseResult(application_id=application.application_id, facts=facts, outcome=outcome, extraction=stats)
