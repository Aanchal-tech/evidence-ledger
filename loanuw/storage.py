"""PostgreSQL persistence for processed loan cases and human review decisions."""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, LargeBinary, String, UniqueConstraint, create_engine, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .pipeline import CaseResult
from .schemas import DocType


class Base(DeclarativeBase):
    pass


JsonType = JSONB().with_variant(JSON(), "sqlite")


class LoanCase(Base):
    __tablename__ = "loan_cases"

    application_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    application: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False)
    facts: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False)
    recommendation: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING_REVIEW")
    final_decision: Mapped[str | None] = mapped_column(String(16))
    review_reason: Mapped[str | None] = mapped_column(String(2000))
    reviewed_by: Mapped[str | None] = mapped_column(String(200))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LoanDocument(Base):
    __tablename__ = "loan_documents"
    __table_args__ = (UniqueConstraint("application_id", "doc_type", name="uq_loan_document_type"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    application_id: Mapped[str] = mapped_column(ForeignKey("loan_cases.application_id", ondelete="CASCADE"), index=True)
    doc_type: Mapped[str] = mapped_column(String(32), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False, default="application/pdf")
    content: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    extracted_fields: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    extraction: Mapped[dict[str, Any] | None] = mapped_column(JsonType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AgentOutput(Base):
    __tablename__ = "agent_outputs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    application_id: Mapped[str] = mapped_column(ForeignKey("loan_cases.application_id", ondelete="CASCADE"), index=True)
    agent_name: Mapped[str] = mapped_column(String(80), nullable=False)
    summary: Mapped[str] = mapped_column(String(4000), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    application_id: Mapped[str] = mapped_column(ForeignKey("loan_cases.application_id", ondelete="CASCADE"), index=True)
    event: Mapped[str] = mapped_column(String(80), nullable=False)
    actor: Mapped[str] = mapped_column(String(200), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(2000))
    details: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def make_engine(database_url: str | None = None):
    url = database_url or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("Set DATABASE_URL or pass --database-url to enable persistence")
    return create_engine(url, pool_pre_ping=True)


def initialize(database_url: str | None = None) -> sessionmaker[Session]:
    engine = make_engine(database_url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def save_processed_case(case_dir, result: CaseResult, database_url: str | None = None) -> None:
    """Persist original PDFs, extracted facts, deterministic recommendation and agent trace."""
    from pathlib import Path

    case_dir = Path(case_dir)
    sessions = initialize(database_url)
    now = _now()
    application = result.facts.application.model_dump(mode="json")
    facts = result.facts.model_dump(mode="json")
    recommendation = result.outcome.model_dump(mode="json")
    stats = {stat.doc_type.value: stat.model_dump(mode="json") for stat in result.extraction}
    with sessions.begin() as session:
        case = session.get(LoanCase, result.application_id)
        if case is not None and case.status != "PENDING_REVIEW":
            raise ValueError(f"case {result.application_id} is already finalized as {case.status}")
        if case is None:
            case = LoanCase(application_id=result.application_id, created_at=now)
            session.add(case)
        case.application = application
        case.facts = facts
        case.recommendation = recommendation
        case.status = "PENDING_REVIEW"
        case.updated_at = now

        for doc in DocType:
            path = case_dir / f"{doc.value}.pdf"
            if not path.exists():
                continue
            content = path.read_bytes()
            stored = session.scalar(select(LoanDocument).where(
                LoanDocument.application_id == result.application_id,
                LoanDocument.doc_type == doc.value,
            ))
            fields = getattr(result.facts, doc.value)
            values = {
                "filename": path.name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "content_type": "application/pdf",
                "content": content,
                "extracted_fields": fields.model_dump(mode="json") if fields else None,
                "extraction": stats.get(doc.value),
            }
            if stored is None:
                session.add(LoanDocument(application_id=result.application_id, doc_type=doc.value,
                                         created_at=now, **values))
            else:
                for key, value in values.items():
                    setattr(stored, key, value)
        for item in result.agent_trace:
            session.add(AgentOutput(application_id=result.application_id, agent_name=item["agent"],
                                    summary=item.get("summary", ""), created_at=now))
        session.add(AuditEvent(application_id=result.application_id, event="PROCESSING_COMPLETED",
                               actor="pipeline", details={"recommendation": recommendation}, created_at=now))


def record_review(application_id: str, decision: str, reason: str, actor: str,
                  database_url: str | None = None) -> dict[str, Any]:
    """Finalize a pending case with a human decision and append an audit event."""
    decision, reason, actor = decision.upper(), reason.strip(), actor.strip()
    if decision not in {"APPROVE", "REJECT"}:
        raise ValueError("decision must be APPROVE or REJECT")
    if not reason:
        raise ValueError("a non-empty review reason is required")
    if not actor:
        raise ValueError("reviewer name is required")
    sessions = initialize(database_url)
    with sessions.begin() as session:
        case = session.get(LoanCase, application_id)
        if case is None:
            raise LookupError(f"case {application_id} was not found")
        if case.status != "PENDING_REVIEW":
            raise ValueError(f"case {application_id} is already finalized as {case.status}")
        now = _now()
        case.status = "APPROVED" if decision == "APPROVE" else "REJECTED"
        case.final_decision = decision
        case.review_reason = reason
        case.reviewed_by = actor
        case.reviewed_at = now
        case.updated_at = now
        session.add(AuditEvent(application_id=application_id, event="HUMAN_REVIEW_COMPLETED", actor=actor,
                               reason=reason, details={"decision": decision}, created_at=now))
        return {"application_id": application_id, "status": case.status, "final_decision": decision,
                "reviewed_by": actor, "review_reason": reason, "reviewed_at": now.isoformat()}
