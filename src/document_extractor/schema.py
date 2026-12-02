"""YAML field schemas and type conversion.

A schema file looks like::

    name: invoice
    description: A commercial invoice.
    fields:
      invoice_number: {type: string, description: The invoice identifier}
      total: {type: number, description: The final amount due}

Supported types: ``string``, ``date`` (ISO ``YYYY-MM-DD`` output), ``number``
(float), ``integer`` and ``array`` of scalar object fields.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

import yaml

SCALAR_TYPES = {"string", "date", "number", "integer"}
TYPES = SCALAR_TYPES | {"array"}
DateOrder = Literal["DMY", "MDY"]
PACKAGE_SCHEMAS = Path(__file__).resolve().parent / "schemas"  # wheel installs
REPO_SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"  # source checkout / editable install


@dataclass
class FieldSpec:
    name: str
    type: str
    description: str
    items: list[FieldSpec] = field(default_factory=list)


@dataclass
class Schema:
    name: str
    description: str
    fields: list[FieldSpec]
    date_order: DateOrder = "DMY"
    decimal_comma: bool = False

    @property
    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]


def resolve_schema_path(name_or_path: str | Path) -> Path:
    """Accept a path, or a bare name like ``invoice`` for a bundled schema."""
    p = Path(name_or_path)
    if p.exists():
        return p
    stem = Path(name_or_path).stem
    for folder in (Path("schemas"), REPO_SCHEMAS, PACKAGE_SCHEMAS):
        candidate = folder / f"{stem}.yaml"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"schema not found: {name_or_path}")


def schema_names() -> list[str]:
    return sorted({p.stem for folder in (Path("schemas"), REPO_SCHEMAS, PACKAGE_SCHEMAS)
                   for p in folder.glob("*.yaml")})


def with_locale(schema: Schema, date_order: DateOrder | None = None, decimal_comma: bool | None = None) -> Schema:
    return replace(schema, date_order=date_order or schema.date_order,
                   decimal_comma=schema.decimal_comma if decimal_comma is None else decimal_comma)


def load_schema(name_or_path: str | Path) -> Schema:
    path = resolve_schema_path(name_or_path)
    data = yaml.safe_load(path.read_text())

    def field_spec(name: str, spec: dict, allow_array: bool) -> FieldSpec:
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: field {name!r} needs a type mapping")
        ftype = spec.get("type", "string")
        items = []
        if ftype == "array" and allow_array:
            children = spec.get("items")
            if not isinstance(children, dict) or not children:
                raise ValueError(f"{path}: array {name!r} needs a mapping of scalar items")
            items = [field_spec(key, child, False) for key, child in children.items()]
        elif ftype not in SCALAR_TYPES:
            raise ValueError(f"{path}: field {name!r} has unknown type {ftype!r}")
        return FieldSpec(name, ftype, str(spec.get("description", "")), items)

    fields = [field_spec(name, spec or {}, True) for name, spec in (data.get("fields") or {}).items()]
    if not fields:
        raise ValueError(f"{path}: schema has no fields")
    order = data.get("date_order", "DMY")
    comma = data.get("decimal_comma", False)
    if order not in ("DMY", "MDY") or not isinstance(comma, bool):
        raise ValueError(f"{path}: expected date_order DMY or MDY and boolean decimal_comma")
    return Schema(str(data.get("name", path.stem)), str(data.get("description", "")), fields, order, comma)


# --------------------------------------------------------------------------- #
# Type conversion
# --------------------------------------------------------------------------- #
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "forty-five": 45, "sixty": 60, "ninety": 90,
}


def parse_date(text: str, date_order: DateOrder = "DMY") -> str | None:
    s = text.strip().lower().replace(",", " ")
    if m := re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s):
        y, mo, d = map(int, m.groups())
    elif m := re.search(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", s):
        d, mo, y = map(int, m.groups())
        if date_order == "MDY":
            d, mo = mo, d
    elif m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\s+(\d{4})\b", s):
        d, mon, y = int(m.group(1)), m.group(2), int(m.group(3))
        if mon not in MONTHS:
            return None
        mo = MONTHS[mon]
    elif m := re.search(r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\s+(\d{4})\b", s):
        mon, d, y = m.group(1), int(m.group(2)), int(m.group(3))
        if mon not in MONTHS:
            return None
        mo = MONTHS[mon]
    else:
        return None
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def parse_decimal(text: str, decimal_comma: bool = False) -> Decimal | None:
    """Read a printed amount without rounding through binary floating point."""
    s = str(text).strip().replace("−", "-")
    # Only accept a complete amount. In particular, never join neighbouring
    # table cells or silently discard a sign when comparing source evidence.
    money = r"(?:[A-Za-z]{3}|[A-Za-z]{1,3}\$|Rs\.|Fr\.|[$€£¥₹])"
    s = re.sub(rf"^{money}\s*|\s*{money}$", "", s).strip()
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1].strip()
    if s.endswith("-"):
        negative, s = True, s[:-1].strip()
    sign = ""
    if s.startswith(("-", "+")):
        sign, s = s[0], s[1:].strip()
    s = re.sub(rf"^{money}\s*|\s*{money}$", "", s)
    if re.fullmatch(r"\d{1,3}(?:[ \u00a0\u202f'’]\d{3})+(?:[.,]\d+)?", s):
        s = re.sub(r"[ \u00a0\u202f'’]", "", s)
    if not re.fullmatch(r"(?:\d[\d,.]*|[.,]\d+)", s):
        return None
    if negative or sign == "-":
        s = "-" + s
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):  # 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:  # 1,234.56
            s = s.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}(?:,\d{3}){2,}", s):
        s = s.replace(",", "")
    elif decimal_comma and "," in s:
        s = s.replace(",", ".")
    elif decimal_comma and re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = s.replace(",", "") if len(tail) == 3 else f"{head.replace(',', '')}.{tail}"
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def parse_number(text: str, decimal_comma: bool = False) -> float | None:
    number = parse_decimal(text, decimal_comma)
    if number is None:
        return None
    value = float(number)
    return value if math.isfinite(value) else None


def parse_integer(text: str, decimal_comma: bool = False) -> int | None:
    s = str(text).lower()
    if m := re.search(r"\(\s*(\d+)\s*\)", s):
        return int(m.group(1))
    if m := re.search(r"[−-]?\d[\d.,]*", s):
        number = parse_decimal(m.group(), decimal_comma)
        return int(number) if number is not None and number == number.to_integral_value() else None
    for word, n in sorted(WORD_NUMBERS.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{word}\b", s):
            return n
    return None


def is_missing(value: Any) -> bool:
    return value is None or isinstance(value, str) and value.strip().lower() in {"", "null", "none", "n/a", "not found"}


def coerce(value: Any, ftype: str, date_order: DateOrder = "DMY", decimal_comma: bool = False) -> Any:
    """Convert a raw model value to the schema type. Returns ``None`` when it cannot."""
    if is_missing(value) or isinstance(value, (dict, list, bool)):
        return None
    if ftype == "string":
        return str(value).strip()
    if ftype == "date":
        return parse_date(str(value), date_order)
    if ftype == "number":
        if isinstance(value, (int, float, Decimal)):
            number = float(Decimal(str(value)))
            return number if math.isfinite(number) else None
        return parse_number(value, decimal_comma)
    if ftype == "integer":
        return int(value) if isinstance(value, int) and not isinstance(value, bool) else parse_integer(str(value), decimal_comma)
    return value
