"""Score typed values, printed locations and duplicate-aware invoice rows."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from decimal import Decimal
from typing import Any

from .models import BBox, ExtractionResult, ScalarValue
from .schema import FieldSpec, Schema


def same(pred: Any, truth: Any, ftype: str) -> bool:
    if pred is None or truth is None:
        return pred is truth
    if ftype == "number":
        return abs(Decimal(str(pred)) - Decimal(str(truth))) < Decimal("0.005")
    if ftype == "integer":
        return pred == truth
    return clean(str(pred)) == clean(str(truth))


def clean(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .,;:")


def iou(a: BBox, b: BBox) -> float:
    def area(box: BBox) -> float:
        return max(0, box[2] - box[0]) * max(0, box[3] - box[1])

    intersection = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.0


@dataclass
class Counts:
    expected: int = 0
    correct: int = 0
    null_expected: int = 0
    null_correct: int = 0
    location_expected: int = 0
    located: int = 0

    def add(self, other: Counts) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    def score(self, pred: ScalarValue | None, truth: Any, spec: FieldSpec, location: dict | None,
              complete: bool) -> None:
        self.expected += 1
        correct = pred is not None and same(pred.value, truth, spec.type)
        if truth is None:
            self.null_expected += 1
            correct = correct and complete and pred.status == "missing"
            self.null_correct += int(correct)
        self.correct += int(correct)
        if location:
            self.location_expected += 1
            if correct and pred.source and pred.source.page == location["page"]:
                self.located += int(iou(pred.source.bbox, location["bbox"]) >= 0.5)


class Metrics:
    def __init__(self):
        self.per_field: dict[str, Counts] = defaultdict(Counts)
        self.rows = Counter(expected=0, predicted=0, matched=0)
        self.flags: Counter[str] = Counter()

    def invoice_rows(self, spec: FieldSpec, predicted: list[dict], expected: list[dict],
                     locations: list[dict], complete: bool) -> None:
        # Match exact rows first, consuming each prediction once. For partial
        # rows, use the greatest remaining cell agreement to score individual cells.
        pairs = []
        for i, row in enumerate(expected):
            for j, cells in enumerate(predicted):
                correct = [k.name for k in spec.items if k.name in cells and same(cells[k.name].value, row[k.name], k.type)
                           and (row[k.name] is not None or complete and cells[k.name].status == "missing")]
                located = 0
                for name in correct:
                    box = locations[i].get(name) if locations else None
                    source = cells[name].source
                    if box and source and source.page == box["page"] and iou(source.bbox, box["bbox"]) >= 0.5:
                        located += 1
                pairs.append((len(correct), located, i, j))
        assigned, used = {}, set()
        self.rows.update(expected=len(expected), predicted=len(predicted))
        for score, _, i, j in sorted(pairs, key=lambda t: (-t[0], -t[1], t[2], t[3])):
            if i not in assigned and j not in used and score:
                assigned[i] = predicted[j]
                used.add(j)
                self.rows["matched"] += int(score == len(spec.items))
        for i, row in enumerate(expected):
            boxes = locations[i] if locations else {}
            for child in spec.items:
                key = f"{spec.name}.{child.name}"
                self.per_field[key].score(assigned.get(i, {}).get(child.name), row[child.name],
                                          child, boxes.get(child.name), complete)

    def score(self, truth: dict, schema: Schema, result: ExtractionResult | None) -> None:
        complete = result is not None and not result.diagnostics.parse_error
        locations = truth.get("locations", {})
        for spec in schema.fields:
            if spec.name not in truth["fields"]:  # older corpora may omit array annotations
                continue
            want = truth["fields"][spec.name]
            field = result.fields.get(spec.name) if result else None
            if spec.items and isinstance(want, list):
                self.invoice_rows(spec, (field.rows or []) if field else [], want, locations.get(spec.name, []), complete)
            else:
                self.per_field[spec.name].score(field, want, spec, locations.get(spec.name), complete)
        if result:
            self.flags.update(check.rule for check in result.issues)

    def merge(self, other: Metrics) -> None:
        for name, counts in other.per_field.items():
            self.per_field[name].add(counts)
        self.rows.update(other.rows)
        self.flags.update(other.flags)

    def report(self) -> dict:
        total = Counts()
        for counts in self.per_field.values():
            total.add(counts)
        denominator = self.rows["expected"] + self.rows["predicted"]
        return {
            "total": asdict(total),
            "per_field": {key: asdict(counts) for key, counts in sorted(self.per_field.items())},
            "line_items": {**self.rows, "f1": 2 * self.rows["matched"] / denominator if denominator else None},
            "validation_flags": dict(self.flags),
        }


def score_answer(text: str, pages: set[int], question: dict) -> dict[str, bool]:
    """Check an accepted phrase or number on token boundaries, ignoring citation markers."""
    answer = clean(re.sub(r"\[\d+\]", "", text))
    correct = any(re.search(r"(?<![\w.,+-])" + re.escape(clean(s)) + r"(?!\w|[.,]\d)", answer)
                  for s in question["answers"])
    cited = question["page"] in pages
    return {"answer_correct": correct, "page_correct": cited, "joint_correct": correct and cited}
