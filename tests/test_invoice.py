import json

import pytest

from document_extractor.extract import extract
from document_extractor.models import FieldValue
from document_extractor.pdf import load_pdf
from document_extractor.schema import load_schema, parse_date, parse_number, resolve_schema_path
from document_extractor.validate import validate

from conftest import truth


@pytest.mark.parametrize("value,expected", [("1.234", 1234), ("0,125", 0.125), ("1.234,56", 1234.56)])
def test_decimal_comma(value, expected):
    assert parse_number(value, decimal_comma=True) == expected


def test_date_order():
    assert parse_date("03/04/2026", "MDY") == "2026-03-04"
    assert parse_date("03/04/2026") == "2026-04-03"


def test_schema_locale_and_row_cells(samples, fake_llm, tmp_path):
    path = tmp_path / "local.yaml"
    path.write_text("date_order: MDY\ndecimal_comma: true\n" +
                    resolve_schema_path("invoice").read_text())
    schema = load_schema(path)
    raw = {"invoice_date": "03/04/2026", "line_items": [
        {"description": "Kalibriersatz", "quantity": "2", "unit_price": "617,28", "amount": "1.234,56"}
    ]}
    result = extract(load_pdf(samples / "invoice-german.pdf"), schema, fake_llm(json.dumps(raw)))
    assert result.fields["invoice_date"].value == "2026-03-04"
    items = result.fields["line_items"]
    assert items.value[0]["amount"] == 1234.56 and items.value[0]["quantity"] == 2
    assert items.rows[0]["unit_price"].raw == "617,28"
    for key, cell in items.rows[0].items():
        assert cell.status == "verified"
        loc = truth("invoice-german")["locations"]["line_items"][0][key]
        assert cell.source.bbox == pytest.approx(loc["bbox"], abs=0.02)
    assert schema.date_order == "MDY" and schema.decimal_comma


@pytest.mark.parametrize("config", ["date_order: YMD", "decimal_comma: 'false'"])
def test_schema_rejects_invalid_locale(tmp_path, config):
    path = tmp_path / "invalid.yaml"
    path.write_text(config + "\nfields: {amount: {type: number}}")
    with pytest.raises(ValueError):
        load_schema(path)


def test_array_rejects_nested_schema(tmp_path):
    path = tmp_path / "nested.yaml"
    path.write_text("fields: {rows: {type: array, items: {nested: {type: array}}}}")
    with pytest.raises(ValueError):
        load_schema(path)


def test_row_grounding_stays_in_its_column(samples, fake_llm):
    name = "invoice-three-page"
    raw = truth(name)["fields"]["line_items"][0].copy()
    raw["amount"] = raw["unit_price"]  # same printed value in both columns
    doc = load_pdf(samples / f"{name}.pdf")
    result = extract(doc, load_schema("invoice"), fake_llm(json.dumps({"line_items": [raw]})))
    cells = result.fields["line_items"].rows[0]
    assert cells["amount"].source.bbox[0] > cells["unit_price"].source.bbox[2]
    assert cells["amount"].source.page == 1
    raw["amount"] = -100  # printed only on the last page
    result = extract(doc, load_schema("invoice"), fake_llm(json.dumps({"line_items": [raw]})))
    assert result.fields["line_items"].rows[0]["amount"].status == "ungrounded"


def test_checks_include_cent_boundary_and_preserve_values():
    values = dict(subtotal=0.1, tax=0.2, total=0.31, currency="CHF",
                  invoice_date="2026-12-01", due_date="2026-12-01",
                  line_items=[dict(quantity=2, unit_price=0.05, amount=0.1)])
    fields = {k: FieldValue(value=v) for k, v in values.items()}
    checks = validate(fields)
    assert {c.rule for c in checks} == {"invoice_total", "row_amount", "line_sum", "currency", "date_order"}
    assert all(c.status == "passed" for c in checks)
    assert fields["total"].value == 0.31


def test_failed_checks_surface_as_issues(samples, fake_llm):
    values = dict(subtotal=100, tax=5, total=105.02, currency="QQQ",
                  invoice_date="2026-12-02", due_date="2026-12-01",
                  line_items=[dict(quantity=2, unit_price=10, amount=99)])
    result = extract(load_pdf(samples / "invoice-credit.pdf"), load_schema("invoice"), fake_llm(json.dumps(values)))
    assert len(result.issues) == 5
    assert result.issues == result.checks and all(issue.status == "failed" for issue in result.issues)
    assert result.fields["line_items"].value[0]["amount"] == 99


def test_missing_operands_skip_checks():
    fields = {k: FieldValue(value=v) for k, v in
              dict(subtotal=0, tax=None, total=0, invoice_date="2026-01-01", due_date=None,
                   line_items=[dict(amount=None)], currency=None).items()}
    assert all(check.status == "skipped" for check in validate(fields))


def test_validation_preserves_printed_cents_beyond_float_precision():
    fields = {k: FieldValue(raw=text, value=parse_number(text)) for k, text in
              dict(subtotal="1,000,000,000,000,000.02", tax="0.00", total="1,000,000,000,000,000.00").items()}
    assert fields["subtotal"].value == fields["total"].value
    assert validate(fields)[0].status == "failed"
