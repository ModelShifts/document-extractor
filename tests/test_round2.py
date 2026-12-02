import csv
import hashlib
import json
import shutil

import pytest
from reportlab.pdfgen.canvas import Canvas

from conftest import FakeLLM, truth
from test_reliability import page
from document_extractor import cli, pipeline
from document_extractor.config import Settings
from document_extractor.extract import extract
from document_extractor.llm import parse_json_object
from document_extractor.metrics import Metrics, score_answer
from document_extractor.models import Document, ExtractionResult, FieldValue
from document_extractor.pdf import load_pdf
from document_extractor.qa import ask
from document_extractor.retrieval import BM25Retriever
from document_extractor.schema import FieldSpec, Schema, load_schema, parse_date, parse_decimal, parse_integer
from document_extractor.validate import validate
from document_extractor.webapp import field_boxes, field_rows


@pytest.mark.parametrize("printed,want", [
    ("(40.00)", -40), ("−40.00", -40), ("40.00-", -40), ("Rs. 100.00", 100),
    ("Fr. 50.00", 50), ("1,234,567", 1234567),
])
def test_amount_spellings(printed, want):
    assert parse_decimal(printed, True) == want


@pytest.mark.parametrize("printed,raw,status", [
    ("10000", "100.00", "ungrounded"), ("(40.00)", "40.00", "ungrounded"),
    ("USD 500.00", "USD 500.00", "verified"), ("$5", "5", "verified"),
    ("€9,5", "9,5", "verified"), ("£50", "50", "verified"),
])
def test_amount_evidence(printed, raw, status):
    doc = Document(path="sample.pdf", pages=[page(1, printed)])
    fv = extract(doc, Schema("s", "", [FieldSpec("a", "number", "")]),
                 FakeLLM(json.dumps({"a": raw}))).fields["a"]
    assert fv.status == status
    if status == "verified":
        assert fv.source.text == printed


def test_date_evidence():
    spec = Schema("s", "", [FieldSpec("issued", "date", "")], date_order="MDY")
    doc = Document(path="s.pdf", pages=[page(1, "Issued 3/4/2026")])
    assert extract(doc, spec, FakeLLM('{"issued":"2026-03-04"}')).fields["issued"].source


def test_strict_types():
    assert parse_date("31/01/2026", "MDY") is None
    assert parse_integer("2.5") is None
    assert validate({"currency": FieldValue(value="usd")})[0].status == "passed"


@pytest.mark.parametrize("reply", ["{}", '{"unrelated":1}'])
def test_schema_keys_require_repair(samples, reply):
    r = extract(load_pdf(samples / "invoice-credit.pdf"), load_schema("invoice"), FakeLLM(reply))
    assert r.diagnostics.parse_error


@pytest.mark.parametrize("reply,credit", [('{"currency":"SGD"}', 0), ('{"due_date":null}', 1),
                                          ('{"due_date":"N/A"}', 0)])
def test_abstention_requires_explicit_null(samples, reply, credit):
    spec = load_schema("invoice")
    r = extract(load_pdf(samples / "invoice-credit.pdf"), spec, FakeLLM(reply))
    m = Metrics()
    m.score(truth("invoice-credit"), spec, r)
    assert m.per_field["due_date"].null_correct == credit


@pytest.mark.parametrize("reply", ["There were four trays.", "Four trays [99].", "Four trays [1][99]."])
def test_qa_requires_valid_citations(samples, reply):
    a = ask(load_pdf(samples / "invoice-three-page.pdf"), "How many storage trays?", FakeLLM(reply), BM25Retriever())
    assert a.answer == "Not found in the document." and not a.citations


def test_first_citation_and_contradiction():
    q = {"answers": ["four"], "page": 2, "reject_answers": ["not four"]}
    assert not score_answer("Four trays [1][2]", [1, 2], q)["page_correct"]
    assert not score_answer("There were not four trays [1]", [2], q)["answer_correct"]
    assert score_answer("Not found in the document.", [], {"abstain": True})["joint_correct"]


def test_row_repetition_partial_and_web_cells(samples):
    row = truth("invoice-credit")["fields"]["line_items"][0]
    data = {"line_items": [row, row, {"description": "Unlisted"}]}
    r = extract(load_pdf(samples / "invoice-credit.pdf"), load_schema("invoice"), FakeLLM(json.dumps(data)))
    assert len(r.fields["line_items"].rows) == 2
    assert len(field_boxes(r)) == 4
    assert any("quantity" in str(row) and "verified" in str(row) for row in field_rows(r))
    partial = extract(load_pdf(samples / "invoice-credit.pdf"), load_schema("invoice"),
                      FakeLLM(json.dumps({"line_items": [{"description": row["description"]}]})))
    assert partial.fields["line_items"].status != "verified"


def test_legacy_cache(tmp_path, samples):
    s = Settings()
    pdf = samples / "invoice-three-page.pdf"
    c = pipeline.ResultCache(tmp_path)
    old_tag = hashlib.sha256(f"extract|invoice|hf|{s.model_name}".encode()).hexdigest()[:16]
    old = tmp_path / f"{pipeline.file_digest(pdf)}-extract-{old_tag}.json"
    data = dict(file=pdf.name, schema="invoice", model=s.model_name, backend="hf",
                fields={"currency": {"value": "USD", "source": {"page": 1, "bbox": [0,0,1,1], "text": "USD"}}})
    old.write_text(json.dumps(data))
    assert old != c._path(pdf, "extract", "invoice", s)
    assert ExtractionResult.model_validate(c.get(pdf, "extract", "invoice", s)).fields["currency"].status == "verified"


def test_window_conflict_prefers_verified(monkeypatch):
    import document_extractor.extract as module
    monkeypatch.setattr(module, "MAX_DOC_CHARS", 30)
    doc = Document(path="s.pdf", pages=[page(1, "10.00", "10.00"), page(2, "Balance 500.00")])
    r = extract(doc, Schema("s", "", [FieldSpec("fee", "number", "")]), FakeLLM(['{"fee":10}', '{"fee":500}']))
    assert r.fields["fee"].source.page == 2
    assert "fee" in r.diagnostics.window_conflicts


def test_chatter_bracket():
    assert parse_json_object('From [Page 1]: {"total":10}') == {"total": 10}


@pytest.mark.parametrize("kind", ["encrypted", "corrupt", "zero-page"])
def test_pdf_errors_cli(kind, tmp_path, capsys):
    p = tmp_path / "bad.pdf"
    if kind == "corrupt":
        p.write_bytes(b"garbage")
    else:
        c = Canvas(str(p), encrypt="secret" if kind == "encrypted" else None)
        if kind == "encrypted":
            c.drawString(10, 10, "private")
        c.save()
    try:
        load_pdf(p)
    except Exception as exc:
        assert kind in str(exc).lower()
        assert type(exc).__module__ == "document_extractor.pdf"
    else:
        pytest.fail("invalid PDF accepted")
    assert cli.main(["extract", str(p), "--schema", "invoice"]) == 2
    assert kind in capsys.readouterr().err.lower()


@pytest.mark.parametrize("fmt", ["csv", "json", "jsonl"])
def test_batch_one_outcome_per_pdf(fmt, samples, tmp_path, monkeypatch):
    monkeypatch.setenv("MS_BACKEND", "api")
    monkeypatch.setenv("MS_MODEL", "mock")
    monkeypatch.setenv("MS_API_BASE", "http://localhost:0")
    monkeypatch.setenv("MS_VISION_MODEL", "")
    monkeypatch.setattr(pipeline, "get_llm", lambda _: FakeLLM(json.dumps(truth("invoice-credit")["fields"])))
    for name in ("invoice-credit.pdf", "invoice-acme-scanned.pdf"):
        shutil.copy(samples/name, tmp_path)
    (tmp_path/"bad.pdf").write_bytes(b"bad")
    out = tmp_path/f"results.{fmt}"
    args = ["--jsonl"] if fmt == "jsonl" else []
    assert cli.main(["batch", str(tmp_path), "--schema", "invoice", "--out", str(out), *args]) == 0
    if fmt == "csv":
        records = list(csv.DictReader(out.read_text().splitlines()))
        assert isinstance(json.loads(records[-1]["line_items"]), list)
    elif fmt == "jsonl":
        records = list(map(json.loads, out.read_text().splitlines()))
    else:
        records = json.loads(out.read_text())
    assert [r["outcome"] for r in records] == ["error", "skipped-no-OCR", "ok"]


def test_cli_locale_override(samples, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "get_llm", lambda _: FakeLLM('{"invoice_date":"03/04/2026","total":"1.234"}'))
    assert cli.main(["extract", str(samples/"invoice-us.pdf"), "--schema", "invoice",
                     "--date-order", "MDY", "--decimal-comma"]) == 0
    fields = json.loads(capsys.readouterr().out)["fields"]
    assert (fields["invoice_date"]["value"], fields["total"]["value"]) == ("2026-03-04", 1234)


def test_omitted_cell_and_clipped_input_do_not_earn_credit(samples):
    raw = {"line_items": [{"description": "Tray", "amount": 10}], "due_date": None}
    annotation = {"fields": {"due_date": None, "line_items": [{**raw["line_items"][0],
                                                               "quantity": None, "unit_price": None}]}}
    schema = load_schema("invoice")
    r = extract(load_pdf(samples/"invoice-credit.pdf"), schema, FakeLLM(json.dumps(raw)))
    r.diagnostics.truncated = True
    m = Metrics()
    m.score(annotation, schema, r)
    assert m.per_field["due_date"].null_correct == 0
    assert m.per_field["line_items.quantity"].omitted == 1
    assert m.report()["line_item_cells"]["null_correct"] == 0


def test_window_duplicate_row_with_and_without_evidence(samples):
    row = truth("invoice-three-page")["fields"]["line_items"][0]
    r = extract(load_pdf(samples/"invoice-three-page.pdf"), load_schema("invoice"),
                FakeLLM(json.dumps({"line_items": [row]})), window_chars=250)
    assert r.diagnostics.windows > 1
    assert r.fields["line_items"].value == [row]
    assert r.fields["line_items"].rows[0]["description"].source.page == 1


def test_direct_empty_document_error():
    from document_extractor.pdf import EmptyPDFError
    with pytest.raises(EmptyPDFError, match="zero-page"):
        extract(Document(path="empty.pdf", pages=[]), load_schema("invoice"), FakeLLM("{}"))


def test_normalized_negative_matches_accounting_evidence():
    doc = Document(path="s.pdf", pages=[page(1, "(1,200.00)")])
    r = extract(doc, load_schema("invoice"), FakeLLM('{"total":-1200}'))
    assert r.fields["total"].source.text == "(1,200.00)"


def test_partial_row_box_coverage_and_custom_scalar_name():
    schema = Schema("s", "", [FieldSpec("invoice.total", "number", ""), FieldSpec("entries", "array", "",
                                      [FieldSpec("amount", "number", "")])])
    annotation = {"fields": {"invoice.total": 3, "entries": [{"amount": 1}, {"amount": 2}]},
                  "locations": {"entries": [{"amount": {"page": 1, "bbox": [0, 0, 2, 2]}}]}}
    m = Metrics()
    m.score(annotation, schema, None)
    assert m.report()["line_item_cells"]["bbox_coverage"] == 0.5
    assert m.report()["scalars"]["expected"] == 1


def test_schema_discovery(tmp_path, monkeypatch):
    from document_extractor.schema import schema_names
    folder = tmp_path/"schemas"
    folder.mkdir()
    (folder/"receipt.yaml").write_text("fields: {amount: {type: number}}\n")
    monkeypatch.chdir(tmp_path)
    assert {"receipt", "invoice", "contract"} <= set(schema_names())


def test_documented_output_schema_matches_model():
    from pathlib import Path
    schema = json.loads((Path(__file__).resolve().parents[1]/"docs/output-schema.json").read_text())
    schema.pop("$schema")
    assert schema == ExtractionResult.model_json_schema(by_alias=True)
