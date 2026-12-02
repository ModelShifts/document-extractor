"""Coerce printed rows and ground their cells on the same visual line."""

from .grounding import SpanIndex, ground_scalar
from .models import FieldValue, ScalarValue, Word
from .schema import FieldSpec, Schema


def _columns(line: list[Word]) -> list[list[Word]]:
    groups: list[list[Word]] = []
    for word in line:
        if not groups or word.bbox[0] - groups[-1][-1].bbox[2] > 14:
            groups.append([])
        groups[-1].append(word)
    return groups


def _cells(raw: dict, spec: FieldSpec, schema: Schema, region: SpanIndex,
           anchor: ScalarValue | None = None) -> dict[str, ScalarValue]:
    columns = {}
    if anchor and anchor.source:
        src = anchor.source
        line = region.line_at[region.position(src)]
        region = SpanIndex([line])
        groups = _columns(line)
        # Some layouts prepend a position number. Start at the description.
        groups = [g for g in groups if round(g[0].bbox[0], 2) >= src.bbox[0]]
        order = ["description", "quantity", "unit_price", "amount"]
        if len(groups) == len(order) and {s.name for s in spec.items} == set(order):
            columns = dict(zip(order, groups))

    cells = {}
    for item in spec.items:
        if item.name == "description" and anchor is not None:
            cells[item.name] = anchor
        else:
            scope = SpanIndex([columns[item.name]]) if item.name in columns else region
            cells[item.name] = ground_scalar(raw.get(item.name), item, schema, scope)
    return cells


def ground_row(raw: dict, spec: FieldSpec, schema: Schema, index: SpanIndex) -> dict[str, ScalarValue]:
    """Rank repeated descriptions by the other cells on their visual lines."""
    desc = next((s for s in spec.items if s.name == "description"), None)
    if desc is None:
        return _cells(raw, spec, schema, index)
    anchor = ground_scalar(raw.get(desc.name), desc, schema, index)
    if anchor.status != "ambiguous":
        return _cells(raw, spec, schema, index if anchor.source else SpanIndex([]), anchor)

    candidates = []
    for line in index.lines:
        region = SpanIndex([line])
        local = ground_scalar(raw.get(desc.name), desc, schema, region)
        if local.source and local.match_score == anchor.match_score:
            cells = _cells(raw, spec, schema, region, local)
            candidates.append((sum(cell.match_score or 0 for cell in cells.values()), cells))
    if not candidates:
        return _cells(raw, spec, schema, SpanIndex([]), anchor)
    best = max(score for score, _ in candidates)
    tied = [cells for score, cells in candidates if score == best]
    cells = tied[0]
    if len(tied) > 1:
        for name, cell in cells.items():
            count = sum(row[name].candidates for row in tied)
            if count:
                cell.status, cell.source, cell.candidates = "ambiguous", None, count
    return cells


def array_value(rows: list[dict[str, ScalarValue]]) -> FieldValue:
    statuses = {cell.status for row in rows for cell in row.values() if cell.status != "missing"}
    status = next((s for s in ("ungrounded", "ambiguous") if s in statuses), "verified")
    values = [{k: v.value for k, v in row.items()} for row in rows]
    return FieldValue(value=values, rows=rows, status=status if statuses else "missing")
