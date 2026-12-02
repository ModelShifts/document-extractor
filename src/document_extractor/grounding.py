"""Link an extracted value back to the words on the page it came from.

The model is asked to copy values exactly as written. We then look for the
best matching run of consecutive words on any page. If the model normalised a
value (for example ``2026-03-14`` instead of ``14 March 2026``), common
spellings of the typed value are tried as well.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any, Iterable

from .models import BBox, Document, ScalarValue, Source, Word
from .pdf import page_lines
from .schema import FieldSpec, Schema, coerce, is_missing, parse_decimal

STRIP = "$€£¥₹ \t.,:;()[]{}\"'|*"
MIN_SCORE = 0.86
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December"]


def norm(token: str) -> str:
    return token.strip(STRIP).lower()


def _key(tokens: Iterable[str]) -> str:
    return " ".join(t for t in (norm(x) for x in tokens) if t)


def variants(raw: str | None, value: Any, ftype: str, date_order: str = "DMY") -> list[str]:
    """Candidate spellings to search for, most specific first."""
    out: list[str] = []
    if raw:
        out.append(str(raw))
    if value is not None and ftype == "number":
        x = float(value)
        out.append(f"{x:.0f}" if x.is_integer() else str(x))
        if float(f"{x:.2f}") == x:
            grouped, plain = f"{x:,.2f}", f"{x:.2f}"
            out += [grouped, plain, grouped.translate(str.maketrans(".,", ",.")), plain.replace(".", ",")]
        if x < 0:
            out += [spelling for candidate in out.copy() if candidate.startswith("-")
                    for spelling in ("(" + candidate[1:] + ")", candidate[1:] + "-", "−" + candidate[1:])]
    elif value is not None and ftype == "date":
        y, m, d = (int(v) for v in str(value).split("-"))
        mon = MONTH_NAMES[m - 1]
        first, second = (m, d) if date_order == "MDY" else (d, m)
        out += [f"{a}{sep}{b}{sep}{y}" for a in (first, f"{first:02}")
                for b in (second, f"{second:02}") for sep in ("/", ".")]
        out += [str(value), f"{d} {mon} {y}",
                f"{mon} {d}, {y}", f"{d} {mon[:3]} {y}"]
    elif value is not None and ftype == "integer":
        out += [f"({value})", str(value)]
    elif value is not None:
        out.append(str(value))
    seen, uniq = set(), []
    for v in out:
        if v and v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def _union(words: list[Word]) -> tuple[float, float, float, float]:
    return (round(min(w.bbox[0] for w in words), 2), round(min(w.bbox[1] for w in words), 2),
            round(max(w.bbox[2] for w in words), 2), round(max(w.bbox[3] for w in words), 2))


STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "by", "is", "as", "at", "this", "that",
        "which", "who", "with", "from", "be", "it", "its", "date", "name"}


def _stems(text: str) -> set[str]:
    out = set()
    for t in text.replace("_", " ").split():
        t = norm(t)
        if len(t) > 3 and t.endswith("s"):
            t = t[:-1]
        if len(t) > 2 and t not in STOP:
            out.add(t[:5])
    return out


class SpanIndex:
    """Reading-order positions and visual line boundaries for one search region."""

    def __init__(self, lines: Iterable[list[Word]]):
        self.words: list[Word] = []
        self.line_at: list[list[Word]] = []
        self.line_start: list[int] = []
        self.positions: dict[str, list[int]] = defaultdict(list)
        self.lines = list(lines)
        for line in self.lines:
            start = len(self.words)
            for word in line:
                self.positions[norm(word.text)].append(len(self.words))
                self.words.append(word)
                self.line_at.append(line)
                self.line_start.append(start)
        self.starts: dict[tuple[int, BBox, str], int] = {}
        self.tokens = [norm(word.text) for word in self.words]

    @classmethod
    def document(cls, doc: Document) -> SpanIndex:
        return cls(line for page in doc.pages for line in page_lines(page))

    def position(self, source: Source) -> int:
        return self.starts[(source.page, source.bbox, source.text)]

    def _label_rank(self, start: int, label: set[str]) -> tuple[int, int]:
        before = self.tokens[self.line_start[start]:start]
        hits = [i for i, token in enumerate(reversed(before)) if _stems(token) & label]
        return len(_stems(" ".join(before)) & label), -min(hits) if hits else 0

    def source_label_rank(self, source: Source | None, hint: str) -> tuple[int, int]:
        return self._label_rank(self.position(source), _stems(hint)) if source else (0, 0)

    def _matches(self, target: str, exact: bool, numeric: bool) -> Iterator[tuple[int, int, float]]:
        tokens = target.split()
        n = len(tokens)
        starts = self.positions.get(tokens[0], ()) if exact else range(len(self.words))
        sizes = [n] if exact else sorted({max(1, n - 1), n, n + 1})
        for start in starts:
            for size in sizes:
                end = start + size
                if end > len(self.words) or self.words[start].page != self.words[end - 1].page:
                    continue
                candidate = " ".join(self.tokens[start:end])
                if exact:
                    if candidate == target:
                        yield start, end, 1.0
                    continue
                if numeric and re.findall(r"[-\d]", target) != re.findall(r"[-\d]", candidate):
                    continue
                if size == n == 1 and len(target) >= 4 and target in candidate:
                    score = 0.95
                else:
                    score = SequenceMatcher(None, candidate, target).ratio()
                if score >= MIN_SCORE:
                    yield start, end, score

    def match(self, field: ScalarValue, spellings: list[str], hint: str = "", numeric: bool = False,
              amount: Decimal | None = None, decimal_comma: bool = False) -> ScalarValue:
        targets = {_key(s.split()) for s in spellings} - {""}
        label = _stems(hint)
        best = (0.0, 0, 0)
        winners: set[tuple[int, int]] = set()
        for exact in (True, False):
            for target in targets:
                for start, end, score in self._matches(target, exact, numeric):
                    if amount is not None:
                        printed = " ".join(w.text for w in self.words[start:end])
                        if parse_decimal(printed, decimal_comma) != amount:
                            continue
                    rank = (score, *self._label_rank(start, label))
                    if rank > best:
                        best = rank
                        winners.clear()
                    if rank == best:
                        winners.add((start, end))
            if winners:
                break
        # A raw spelling and a normalized spelling may describe the same occurrence.
        winners = {(a, b) for a, b in winners if not any(
            c <= a and b <= d and (a, b) != (c, d) for c, d in winners)}
        field.candidates = len(winners)
        if winners:
            field.match_score = best[0]
        if len(winners) == 1:
            start, end = winners.pop()
            words = self.words[start:end]
            field.source = Source(page=words[0].page, bbox=_union(words), text=" ".join(w.text for w in words))
            self.starts[(field.source.page, field.source.bbox, field.source.text)] = start
            field.status = "verified"
        elif winners:
            field.status = "ambiguous"
        else:
            field.status = "ungrounded"
        return field


def ground_scalar(raw: Any, spec: FieldSpec, schema: Schema, index: SpanIndex) -> ScalarValue:
    value = coerce(raw, spec.type, schema.date_order, schema.decimal_comma)
    cell = ScalarValue(value=value, raw=str(raw) if raw is not None else None)
    if value is None:
        if not is_missing(raw):
            cell.status = "ungrounded"
        return cell
    spellings = variants(cell.raw, value, spec.type, schema.date_order)
    amount = None
    if spec.type == "number":
        amount = parse_decimal(raw, schema.decimal_comma) if isinstance(raw, str) else Decimal(str(raw))
    return index.match(cell, spellings, f"{spec.name} {spec.description}", spec.type != "string",
                       amount=amount, decimal_comma=schema.decimal_comma)


def find_span(doc: Document, text: str, words: list[Word] | None = None,
              hint: str = "") -> tuple[float, list[Word]] | None:
    """Return the unique matching span and its score."""
    if words is not None:
        pages = [page.model_copy(update={"words": [w for w in words if w.page == page.number]}) for page in doc.pages]
        doc = doc.model_copy(update={"pages": pages})
    index = SpanIndex.document(doc)
    match = index.match(ScalarValue(value=text, raw=text), [text], hint)
    if match.source is None:
        return None
    start = index.position(match.source)
    return match.match_score, index.words[start:start + len(match.source.text.split())]


def ground(doc: Document, raw: str | None, value: Any, ftype: str = "string", hint: str = "") -> Source | None:
    """Return the unique best source when the value can be grounded."""
    index = SpanIndex.document(doc)
    return index.match(ScalarValue(raw=raw, value=value), variants(raw, value, ftype), hint, ftype != "string",
                       amount=parse_decimal(raw or str(value)) if ftype == "number" else None).source
