"""Deterministic checks on typed invoice values."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from .models import Check, FieldValue, ScalarValue
from .schema import parse_decimal

CENT = Decimal("0.01")
# ISO 4217 Maintenance Agency (SIX), List One, currency and fund codes.
# https://www.six-group.com/en/products-services/financial-information/data-standards.html
CURRENCIES = frozenset("""
AED AFN ALL AMD AOA ARS AUD AWG AZN BAM BBD BDT BHD BIF BMD BND BOB BOV BRL BSD BTN BWP BYN BZD
CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR FJD FKP
GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK JMD JOD JPY KES KGS KHR
KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN
MXV MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN PYG QAR RON RSD RUB RWF SAR SBD
SCR SDG SEK SGD SHP SLE SOS SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX
USD USN UYI UYU UYW UZS VED VES VND VUV WST XAD XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF XPD
XPF XPT XSU XTS XUA XXX YER ZAR ZMW ZWG
""".split())


def _decimal(value: Any, cell: ScalarValue | None, decimal_comma: bool) -> Decimal | None:
    if not isinstance(value, (int, float, Decimal)) or isinstance(value, bool):
        return None
    if cell and cell.raw:
        printed = parse_decimal(cell.raw, decimal_comma)
        if printed is not None and float(printed) == value:
            return printed
    number = Decimal(str(value))
    return number if number.is_finite() else None


def validate(fields: dict[str, FieldValue], decimal_comma: bool = False) -> list[Check]:
    values = {key: field.value for key, field in fields.items()}
    checks = []

    def record(rule: str, keys: list[str], ok: bool | None, message: str) -> None:
        status = "skipped" if ok is None else ("passed" if ok else "failed")
        checks.append(Check(rule=rule, fields=keys, status=status, message=message))

    keys = ["subtotal", "tax", "total"]
    if all(k in values for k in keys):
        sub, tax, total = (_decimal(values[k], fields[k], decimal_comma) for k in keys)
        ok = None if None in (sub, tax, total) else abs(sub + tax - total) <= CENT
        record("invoice_total", keys, ok, "Subtotal plus tax must equal total within 0.01.")

    if "line_items" in values:
        rows = values["line_items"]
        rows = rows if isinstance(rows, list) else []
        amounts = []
        evidence = fields["line_items"].rows or []
        for i, row in enumerate(rows):
            cells = evidence[i] if i < len(evidence) else {}
            qty, unit, amount = (_decimal(row.get(k), cells.get(k), decimal_comma)
                                 for k in ("quantity", "unit_price", "amount"))
            amounts.append(amount)
            ok = None if None in (qty, unit, amount) else abs(qty * unit - amount) <= CENT
            record("row_amount", [f"line_items[{i}].{k}" for k in ("quantity", "unit_price", "amount")],
                   ok, "Quantity times unit price must equal row amount within 0.01.")
        if "subtotal" in values:
            sub = _decimal(values["subtotal"], fields["subtotal"], decimal_comma)
            ok = None if sub is None or not amounts or None in amounts else abs(sum(amounts) - sub) <= CENT
            record("line_sum", ["line_items", "subtotal"], ok, "Row amounts must sum to subtotal within 0.01.")

    if "due_date" in values and "invoice_date" in values:
        try:
            ok = date.fromisoformat(values["due_date"]) >= date.fromisoformat(values["invoice_date"])
        except (ValueError, TypeError):
            ok = None
        record("date_order", ["invoice_date", "due_date"], ok, "Due date must be on or after invoice date.")

    if "currency" in values:
        code = values["currency"]
        record("currency", ["currency"], None if code is None else str(code).upper() in CURRENCIES,
               "Expected an ISO 4217 alphabetic currency code.")
    return checks
