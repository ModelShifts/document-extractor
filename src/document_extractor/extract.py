"""Schema-driven extraction with bounded prompts and auditable evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .grounding import SpanIndex, ground_scalar
from .line_items import array_value, ground_row
from .llm import LLM, Message, OutputLengthError, parse_json_object
from .models import Diagnostics, Document, ExtractionResult, FieldValue
from .pdf import EmptyPDFError, document_text
from .schema import FieldSpec, Schema
from .validate import validate
from .windows import page_windows

SYSTEM = "You extract fields from business documents. Reply with a single JSON object and nothing else."
MAX_DOC_CHARS = 12000


def build_prompt(doc: Document, schema: Schema) -> list[Message]:
    lines = []
    for field in schema.fields:
        line = f"- {field.name} ({field.type}): {field.description}"
        if field.items:
            keys = ", ".join(f"{s.name} ({s.type})" for s in field.items)
            line += f". Return an array of row objects with keys {keys}."
        lines.append(line)
    user = (
        f"Document type: {schema.name}. {schema.description}\n"
        f"Numeric date order: {schema.date_order}. Decimal comma: {schema.decimal_comma}.\n\n"
        "Fields to extract:\n" + "\n".join(lines) + "\n\n"
        "Copy values exactly as printed, including number and date formats. "
        "For amounts copy only the number. Do not infer, convert or calculate. "
        "Return one JSON object with the listed keys. Use null for absent fields and cells. "
        "Include only rows visible in this excerpt, in printed order.\n\n"
        "Document text (columns separated by |):\n<<<\n" + document_text(doc) + "\n>>>"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _read(window: Document, schema: Schema, llm: LLM, diagnostics: Diagnostics) -> dict[str, Any]:
    messages = build_prompt(window, schema)
    complete = getattr(llm, "complete_json", llm.complete)
    budget = None
    for attempt in range(2):
        try:
            reply = complete(messages, max_new_tokens=budget) if budget else complete(messages)
        except OutputLengthError:
            diagnostics.output_length = True
            budget = llm.max_new_tokens * 2
            continue
        try:
            data = parse_json_object(reply)
            if not set(data).intersection(schema.field_names):
                raise ValueError("reply contains no requested schema keys")
            for spec in schema.fields:
                raw = data.get(spec.name)
                if raw is None:
                    continue
                if spec.items:
                    if not isinstance(raw, list) or not all(isinstance(row, dict) for row in raw):
                        raise ValueError(f"{spec.name} must be an array of objects")
                    keys = {item.name for item in spec.items}
                    if any(not keys.intersection(row) for row in raw):
                        raise ValueError(f"{spec.name} row contains no requested cell keys")
                    if any(isinstance(row.get(item.name), (dict, list)) for row in raw for item in spec.items):
                        raise ValueError(f"{spec.name} rows must contain scalar cells")
                elif isinstance(raw, (dict, list)):
                    raise ValueError(f"{spec.name} must be a scalar")
            if attempt:
                diagnostics.repaired = True
            return data
        except ValueError as exc:
            if not attempt:
                messages = [*messages, {"role": "assistant", "content": reply},
                            {"role": "user", "content": f"Repair your reply. {exc}. Return one valid JSON object."}]
    diagnostics.parse_error = True
    diagnostics.failed_windows.append([p.number for p in window.pages])
    return {}


def _merge_scalar(spec: FieldSpec, schema: Schema, replies: list[tuple[dict, SpanIndex]],
                  document: SpanIndex, diagnostics: Diagnostics) -> FieldValue:
    # Prefer values supported in their own window. Compare label proximity
    # across windows too, then check the selected spelling for document-wide ties.
    if len(replies) == 1:
        data, region = replies[0]
        cell = ground_scalar(data.get(spec.name), spec, schema, region)
        cell.provided = spec.name in data
        return FieldValue(**cell.model_dump())
    choices = []
    for data, region in replies:
        cell = ground_scalar(data.get(spec.name), spec, schema, region)
        cell.provided = spec.name in data
        label = region.source_label_rank(cell.source, f"{spec.name} {spec.description}")
        rank = (cell.value is not None, cell.status == "verified", cell.match_score or 0, label,
                cell.raw is not None, cell.provided)
        choices.append((rank, cell, data.get(spec.name)))
    if not choices:
        return FieldValue()
    distinct = list(dict.fromkeys(cell.value for _, cell, _ in choices if cell.value is not None))
    if len(distinct) > 1:
        diagnostics.window_conflicts[spec.name] = distinct
    best = max(rank for rank, _, _ in choices)
    tied = [(cell, raw) for rank, cell, raw in choices if rank == best]
    chosen, raw = tied[0]
    if chosen.candidates and len({c.value for c, _ in tied}) > 1:
        chosen.status, chosen.source = "ambiguous", None
        chosen.candidates = sum(c.candidates for c, _ in tied)
    elif chosen.value is not None:
        # Preserve JSON numeric inputs; a string like "1.234" has locale-specific semantics.
        chosen = ground_scalar(raw, spec, schema, document)
        chosen.provided = True
    return FieldValue(**chosen.model_dump())


def extract(doc: Document, schema: Schema, llm: LLM, backend: str = "",
            window_chars: int | None = None) -> ExtractionResult:
    if not doc.pages:
        raise EmptyPDFError(f"{doc.path}: zero-page PDF")
    diagnostics = Diagnostics()
    replies = []
    for window, truncated in page_windows(doc, window_chars or MAX_DOC_CHARS):
        diagnostics.windows += 1
        diagnostics.truncated |= truncated
        replies.append((_read(window, schema, llm, diagnostics), SpanIndex.document(window)))

    index = replies[0][1] if len(replies) == 1 else SpanIndex.document(doc)
    fields = {}
    for spec in schema.fields:
        if spec.items:
            arrays = [(data[spec.name], region) for data, region in replies if data.get(spec.name) is not None]
            rows = [ground_row(row, spec, schema, region) for array, region in arrays for row in array]
            fields[spec.name] = array_value(rows) if arrays else FieldValue(
                provided=any(spec.name in data for data, _ in replies))
        else:
            fields[spec.name] = _merge_scalar(spec, schema, replies, index, diagnostics)
    checks = validate(fields, schema.decimal_comma)
    return ExtractionResult(file=Path(doc.path).name, schema=schema.name, backend=backend,
                            model=getattr(llm, "name", "unknown"), fields=fields, diagnostics=diagnostics,
                            checks=checks, issues=[check for check in checks if check.status == "failed"])
