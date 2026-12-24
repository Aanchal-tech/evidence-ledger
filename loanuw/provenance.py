"""Best-effort exact source matching for extracted scalar values."""
from __future__ import annotations

import datetime as dt
import io
import re
from decimal import Decimal, InvalidOperation
from typing import Any

import pdfplumber
from pydantic import BaseModel


def pdf_pages(content: bytes) -> list[str]:
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        return [(page.extract_text() or "").strip() for page in pdf.pages]


def _flatten(value: Any, prefix: str = ""):
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            path = f"{prefix}.{name}" if prefix else name
            yield from _flatten(getattr(value, name), path)
    elif isinstance(value, dict):
        for name, child in value.items():
            path = f"{prefix}.{name}" if prefix else str(name)
            yield from _flatten(child, path)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _flatten(child, f"{prefix}[{index}]")
    elif value is not None:
        yield prefix, value


def _compact(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _numeric_value(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _date_candidates(value: dt.date) -> list[str]:
    return [value.isoformat(), f"{value.month}/{value.day}/{value.year}",
            f"{value.month:02d}/{value.day:02d}/{value.year}",
            f"{value.month}-{value.day}-{value.year}",
            f"{value.strftime('%B')} {value.day}, {value.year}"]


def _find(value: Any, pages: list[str]) -> tuple[int | None, str | None, str]:
    is_number = isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)
    candidates = _date_candidates(value) if isinstance(value, dt.date) else ([] if is_number else [str(value)])
    normalized_candidates = [_compact(item) for item in candidates if item]
    for page_number, text in enumerate(pages, start=1):
        compact_text = _compact(text)
        for candidate in normalized_candidates:
            if candidate and candidate in compact_text:
                matching_line = next((line.strip() for line in text.splitlines()
                                      if candidate in _compact(line)), text)
                return page_number, matching_line[:320], "EXACT_TEXT_MATCH"

    if is_number:
        target = Decimal(str(value))
        number_pattern = re.compile(r"(?<![A-Za-z])[-+]?\$?\s*\d[\d,]*(?:\.\d+)?%?(?![A-Za-z])")
        for page_number, text in enumerate(pages, start=1):
            for line in text.splitlines():
                for match in number_pattern.finditer(line):
                    if _numeric_value(match.group()) == target:
                        return page_number, line.strip()[:320], "EXACT_NUMBER_MATCH"
    return None, None, "NOT_FOUND"


def build_field_sources(fields: dict[str, Any] | BaseModel | None, source_file: str,
                        pages: list[str]) -> list[dict[str, Any]]:
    """Attach each extracted leaf value to a page and printed line when found."""
    if fields is None:
        return []
    if isinstance(fields, BaseModel):
        data = fields.model_dump(mode="json")
    else:
        data = fields
    sources = []
    for path, value in _flatten(data):
        page, snippet, match_type = _find(value, pages)
        sources.append({"field_path": path, "value": value, "source_file": source_file,
                        "page_number": page, "snippet": snippet, "match_type": match_type})
    return sources
