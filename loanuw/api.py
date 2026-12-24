"""Small human review API. Run with ``uvicorn loanuw.api:app --reload``."""
from __future__ import annotations

import hmac
import os
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from starlette.middleware.cors import CORSMiddleware

from .provenance import build_field_sources, pdf_pages
from .storage import AgentOutput, AuditEvent, LoanCase, LoanDocument, initialize, record_review

app = FastAPI(title="Loan Underwriting Review API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["X-Review-Key", "Content-Type"],
)


@lru_cache(maxsize=1)
def _sessions():
    return initialize()


def require_review_key(x_review_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("LOANUW_REVIEW_API_KEY")
    if not expected:
        raise HTTPException(status_code=503, detail="LOANUW_REVIEW_API_KEY is not configured")
    if not x_review_key or not hmac.compare_digest(x_review_key, expected):
        raise HTTPException(status_code=401, detail="valid X-Review-Key header required")


class ReviewRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    decision: Literal["APPROVE", "REJECT"]
    reason: str = Field(min_length=1, max_length=2000)
    reviewer: str = Field(min_length=1, max_length=200)


def _case_summary(case: LoanCase) -> dict:
    return {
        "application_id": case.application_id,
        "status": case.status,
        "application": case.application,
        "recommendation": case.recommendation,
        "final_decision": case.final_decision,
        "review_reason": case.review_reason,
        "reviewed_by": case.reviewed_by,
        "reviewed_at": case.reviewed_at.isoformat() if case.reviewed_at else None,
        "created_at": case.created_at.isoformat(),
        "updated_at": case.updated_at.isoformat(),
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/cases", dependencies=[Depends(require_review_key)])
def list_cases(status: str | None = None) -> list[dict]:
    sessions = _sessions()
    with sessions() as session:
        query = select(LoanCase).order_by(LoanCase.created_at.desc())
        if status:
            query = query.where(LoanCase.status == status.upper())
        return [_case_summary(case) for case in session.scalars(query)]


@app.get("/cases/{application_id}", dependencies=[Depends(require_review_key)])
def get_case(application_id: str) -> dict:
    sessions = _sessions()
    with sessions() as session:
        case = session.get(LoanCase, application_id)
        if case is None:
            raise HTTPException(status_code=404, detail="case not found")
        documents = session.scalars(select(LoanDocument).where(
            LoanDocument.application_id == application_id).order_by(LoanDocument.doc_type))
        agents = session.scalars(select(AgentOutput).where(
            AgentOutput.application_id == application_id).order_by(AgentOutput.id))
        audit = session.scalars(select(AuditEvent).where(
            AuditEvent.application_id == application_id).order_by(AuditEvent.id))
        body = _case_summary(case)
        body["facts"] = case.facts
        document_views = []
        for doc in documents:
            source_pages = pdf_pages(doc.content)
            document_views.append({
                "doc_type": doc.doc_type,
                "filename": doc.filename,
                "sha256": doc.sha256,
                "content_type": doc.content_type,
                "size_bytes": len(doc.content),
                "extracted_fields": doc.extracted_fields,
                "extraction": doc.extraction,
                "field_sources": build_field_sources(doc.extracted_fields, doc.filename, source_pages),
            })
        body["documents"] = document_views
        body["agent_outputs"] = [{"agent": agent.agent_name, "summary": agent.summary,
                                  "created_at": agent.created_at.isoformat()} for agent in agents]
        body["audit_log"] = [{"event": event.event, "actor": event.actor, "reason": event.reason,
                              "details": event.details, "created_at": event.created_at.isoformat()}
                             for event in audit]
        return body


@app.post("/cases/{application_id}/review", dependencies=[Depends(require_review_key)])
def review_case(application_id: str, request: ReviewRequest) -> dict:
    try:
        return record_review(application_id, request.decision, request.reason, request.reviewer)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
