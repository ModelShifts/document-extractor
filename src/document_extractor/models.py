"""Data models shared by the extractor, the Q&A module and the web demo."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

BBox = tuple[float, float, float, float]  # x0, top, x1, bottom in PDF points, origin top-left


class Word(BaseModel):
    text: str
    page: int  # 1-based
    bbox: BBox


class Page(BaseModel):
    number: int  # 1-based
    width: float
    height: float
    words: list[Word] = Field(default_factory=list)
    ocr: bool = False  # True when the words came from OCR instead of the PDF text layer


class Document(BaseModel):
    path: str
    pages: list[Page]

    @property
    def words(self) -> list[Word]:
        return [w for p in self.pages for w in p.words]


class Source(BaseModel):
    page: int
    bbox: BBox
    text: str


Scalar = str | int | float | None


class ScalarValue(BaseModel):
    value: Scalar = None
    raw: str | None = None  # the text the model returned before type conversion
    source: Source | None = None
    status: Literal["verified", "ambiguous", "ungrounded", "missing"] = "missing"
    match_score: float | None = None
    candidates: int = 0
    # None means an older result did not record the distinction.
    provided: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def legacy_status(cls, data: Any) -> Any:
        if isinstance(data, dict) and "status" not in data:
            status = "verified" if data.get("source") else "missing" if data.get("value") is None else "ungrounded"
            return {**data, "status": status}
        return data


class FieldValue(ScalarValue):
    value: Scalar | list[dict[str, Scalar]] = None
    rows: list[dict[str, ScalarValue]] | None = None


class Check(BaseModel):
    rule: str
    fields: list[str]
    status: Literal["passed", "failed", "skipped"]
    message: str


class Diagnostics(BaseModel):
    windows: int = 0
    truncated: bool = False
    repaired: bool = False
    parse_error: bool = False
    window_conflicts: dict[str, list[Scalar]] = Field(default_factory=dict)
    output_length: bool = False
    failed_windows: list[list[int]] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    file: str
    schema_name: str = Field(alias="schema")
    backend: str
    model: str
    fields: dict[str, FieldValue]
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)
    checks: list[Check] = Field(default_factory=list)
    issues: list[Check] = Field(default_factory=list)

    model_config = {"populate_by_name": True}

    def values(self) -> dict[str, Any]:
        return {k: v.value for k, v in self.fields.items()}

    def to_json_dict(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True)


class Citation(BaseModel):
    n: int
    page: int
    bbox: BBox
    text: str


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    backend: str
    model: str
    retriever: str
