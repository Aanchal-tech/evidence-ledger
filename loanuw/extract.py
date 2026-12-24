"""Step 2 of the pipeline: PDF -> text -> LLM -> validated Pydantic model.

The LLM only *transcribes*. Its output is untrusted until it passes Pydantic
validation; a failed validation is sent back once or twice for correction, and
if it still fails the document is marked unreadable (the case then goes to a
human, it is never silently dropped).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pdfplumber
from pydantic import BaseModel

from .llm import LLMClient
from .prompts import MODELS, SYSTEM_PROMPT, build_retry_prompt, build_user_prompt
from .schemas import DocType


class ExtractionStats(BaseModel):
    doc_type: DocType
    ok: bool
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str | None = None


def read_pdf_text(path: Path) -> str:
    """Text layer of every page, with page markers (useful later for traceability)."""
    with pdfplumber.open(path) as pdf:
        pages = [f"--- PAGE {i} ---\n{(p.extract_text() or '').strip()}" for i, p in enumerate(pdf.pages, start=1)]
    return "\n".join(pages)


def has_text(document_text: str) -> bool:
    return bool(re.sub(r"--- PAGE \d+ ---|\s", "", document_text))


def parse_json_object(raw: str) -> dict:
    """Pull one JSON object out of a model reply (tolerates ```json fences and chatter)."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("top-level JSON value must be an object")
    return data


def _short(err: Exception, limit: int = 900) -> str:
    msg = " ".join(str(err).split())
    return msg if len(msg) <= limit else msg[:limit] + " ..."


class LLMExtractor:
    def __init__(self, client: LLMClient, max_attempts: int = 3):
        self.client = client
        self.max_attempts = max_attempts

    def extract(self, doc_type: DocType, document_text: str) -> tuple[BaseModel | None, ExtractionStats]:
        stats = ExtractionStats(doc_type=doc_type, ok=False)
        if not has_text(document_text):
            stats.error = "no text layer in the PDF (scanned image?); OCR is not implemented yet"
            return None, stats

        started = time.perf_counter()
        messages = [{"role": "user", "content": build_user_prompt(doc_type, document_text)}]
        model = MODELS[doc_type]
        fields = None
        for attempt in range(1, self.max_attempts + 1):
            resp = self.client.complete(SYSTEM_PROMPT, messages)
            stats.attempts = attempt
            stats.input_tokens += resp.input_tokens
            stats.output_tokens += resp.output_tokens
            try:
                fields = model.model_validate(parse_json_object(resp.text))
                stats.ok, stats.error = True, None
                break
            except ValueError as exc:  # includes pydantic.ValidationError
                stats.error = _short(exc)
                messages += [
                    {"role": "assistant", "content": resp.text},
                    {"role": "user", "content": build_retry_prompt(stats.error)},
                ]
        stats.seconds = round(time.perf_counter() - started, 3)
        return fields, stats
