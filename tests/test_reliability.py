import json

import httpx
import pytest
from openai import BadRequestError, OpenAI

import document_extractor.extract as extraction
from document_extractor.config import Settings
from document_extractor.extract import extract
from document_extractor.llm import APIChat
from document_extractor.models import Document, Page, Word
from document_extractor.pdf import document_text, load_pdf
from document_extractor.schema import FieldSpec, Schema, load_schema
from document_extractor.windows import page_windows

from conftest import truth


def page(number, *lines, word_width=40):
    words = []
    for y, line in enumerate(lines, 1):
        for x, token in enumerate(line.split(), 1):
            words.append(Word(page=number, text=token, bbox=(x * 50, y * 20, x * 50 + word_width, y * 20 + 10)))
    return Page(number=number, width=600, height=800, words=words)


def test_status_and_label_ranking(fake_llm):
    schema = Schema("invoice", "", [FieldSpec(k, "number", "") for k in ("total", "fee", "tax", "subtotal")])
    doc = Document(path="test.pdf", pages=[page(1, "Total 451.23", "Widget 9.50", "Clip 9.50", "Tray 451.23")])
    result = extract(doc, schema, fake_llm('{"total":451.23,"fee":9.5,"tax":123}'))
    total, fee, tax, subtotal = result.fields.values()
    assert total.source.bbox[1] == 20 and total.status == "verified"
    assert (total.candidates, total.match_score) == (1, 1)
    assert (fee.status, fee.candidates, fee.match_score, fee.source) == ("ambiguous", 2, 1, None)
    assert (tax.status, tax.candidates, tax.source) == ("ungrounded", 0, None)
    assert subtotal.status == "missing" and subtotal.match_score is None


@pytest.mark.parametrize("bad", ["oops", '[{"total":2}]', '{"total":[2]}', '{"line_items":[2]}', '{"line_items":[{}]}', '{"line_items":[{"amount":[2]}]}'])
def test_one_repair_then_explicit_failure(samples, fake_llm, bad):
    doc = load_pdf(samples / "invoice-credit.pdf")
    llm = fake_llm([bad, '{"total":"-148.50"}'])
    fixed = extract(doc, load_schema("invoice"), llm)
    assert fixed.diagnostics.repaired and not fixed.diagnostics.parse_error
    assert llm.prompts[1][-2]["content"] == bad and len(llm.prompts) == 2
    assert fixed.fields["total"].source.page == 1

    llm = fake_llm([bad, "{"])
    failed = extract(doc, load_schema("invoice"), llm)
    assert failed.diagnostics.parse_error and not failed.diagnostics.repaired
    assert failed.diagnostics.failed_windows == [[1]] and len(llm.prompts) == 2


@pytest.mark.parametrize("unsupported", [False, True])
def test_api_json_mode_and_fallback(unsupported):
    calls = []

    def respond(request):
        data = json.loads(request.content)
        calls.append(data)
        if unsupported and "response_format" in data:
            return httpx.Response(400, json={"error": {"message": "Unsupported response_format"}})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]})

    chat = APIChat(Settings(model="test", api_base="https://unused.invalid/v1"))
    with OpenAI(api_key="fake", http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        chat.client = client
        assert chat.complete_json([{"role": "user", "content": "give JSON"}]) == "{}"
        assert calls[0]["response_format"] == {"type": "json_object"}
        assert len(calls) == 1 + unsupported
        chat.complete_json([])
        assert len(calls) == 2 + unsupported
        if unsupported:
            assert "response_format" not in calls[-1]
        chat.complete([{"role": "user", "content": "question"}])
        assert "response_format" not in calls[-1]


def test_api_does_not_retry_unrelated_errors(monkeypatch):
    chat = APIChat(Settings(model="test", api_base="https://unused.invalid/v1"))
    error = BadRequestError("model not found", response=httpx.Response(400, request=httpx.Request("POST", "https://unused.invalid")),
                            body=None)
    def fail(*args, **kwargs):
        assert "response_format" in kwargs
        raise error
    monkeypatch.setattr(chat, "_request", fail)
    with pytest.raises(BadRequestError):
        chat.complete_json([])


def test_page_windows_merge_late_total_and_rows(samples, fake_llm, monkeypatch):
    name = "invoice-three-page"
    doc = load_pdf(samples / f"{name}.pdf")
    page_sizes = [len(document_text(doc.model_copy(update={"pages": [p]}))) for p in doc.pages]
    monkeypatch.setattr(extraction, "MAX_DOC_CHARS", max(page_sizes))
    windows = list(page_windows(doc, max(page_sizes)))
    assert len(windows) > 1
    fields = truth(name)["fields"]
    by_page = [fields["line_items"][:2], fields["line_items"][2:4], fields["line_items"][4:]]
    replies = []
    for window, _ in windows:
        nums = [p.number for p in window.pages]
        data = {"line_items": [row for n in nums for row in by_page[n - 1]]}
        if 1 in nums:
            data.update(invoice_number=fields["invoice_number"], total="30.00")
        if 3 in nums:
            data.update(total="500.00", subtotal="500.00")
        replies.append(json.dumps(data))
    result = extract(doc, load_schema("invoice"), fake_llm(replies))
    assert result.fields["invoice_number"].source.page == 1
    assert result.fields["total"].value == 500 and result.fields["total"].source.page == 3
    assert result.fields["line_items"].value == fields["line_items"]
    assert [row["amount"].source.page for row in result.fields["line_items"].rows] == [1, 1, 2, 2, 3]
    assert result.diagnostics.windows == len(windows) and not result.diagnostics.truncated


def test_oversized_page_and_truncation(fake_llm, monkeypatch):
    doc = Document(path="dense.pdf", pages=[page(1, "a" * 100, "marker end", "final section")])
    monkeypatch.setattr(extraction, "MAX_DOC_CHARS", 27)
    llm = fake_llm('{"marker":null}')
    result = extract(doc, Schema("small", "", [FieldSpec("marker", "string", "")]), llm)
    assert result.diagnostics.truncated and result.diagnostics.windows > 1
    prompts = [messages[-1]["content"].split("<<<\n")[1].split("\n>>>")[0] for messages in llm.prompts]
    assert max(map(len, prompts)) <= 27
    assert any("final section" in prompt for prompt in prompts)


def test_window_parse_failure_preserves_other_pages(fake_llm, monkeypatch):
    doc = Document(path="test.pdf", pages=[page(1, "First field"), page(2, "Ref printed")])
    monkeypatch.setattr(extraction, "MAX_DOC_CHARS", 24)
    result = extract(doc, Schema("small", "", [FieldSpec("ref", "string", "")]),
                     fake_llm(["invalid", "invalid again", '{"ref":"printed"}']))
    assert result.diagnostics.failed_windows == [[1]]
    assert result.fields["ref"].source.page == 2


@pytest.mark.parametrize("amount, status, candidates", [(20, "verified", 1), (10, "ambiguous", 2)])
def test_repeated_descriptions_use_row_evidence(fake_llm, amount, status, candidates):
    doc = Document(path="rows.pdf", pages=[page(1, "Tray 1 10 10", "Tray 1 10 10", "Tray 2 10 20", word_width=25)])
    row = {"description": "Tray", "quantity": amount // 10, "unit_price": 10, "amount": amount}
    result = extract(doc, load_schema("invoice"), fake_llm(json.dumps({"line_items": [row]})))
    cells = result.fields["line_items"].rows[0]
    assert all(cell.status == status and cell.candidates == candidates for cell in cells.values())
    if status == "verified":
        assert all(cell.source.bbox[1] == 60 for cell in cells.values())


def test_window_tie_across_pages_has_no_source(fake_llm, monkeypatch):
    doc = Document(path="test.pdf", pages=[page(1, "Ref AA"), page(2, "Ref BB")])
    monkeypatch.setattr(extraction, "MAX_DOC_CHARS", 20)
    schema = Schema("test", "", [FieldSpec("ref", "string", "")])
    for replies in (['{"ref":"AA"}', '{"ref":"BB"}'], ['{"ref":"AA"}', '{"ref":"AA"}']):
        result = extract(doc, schema, fake_llm(replies))
        field = result.fields["ref"]
        if "BB" in replies[1]:
            assert field.status == "ambiguous" and field.candidates == 2 and not field.source
        else:
            assert field.source.page == 1  # the second reply lacks local evidence


@pytest.mark.parametrize("always_short", [False, True])
def test_length_retry_increases_budget(samples, always_short):
    calls = []
    def respond(request):
        calls.append(json.loads(request.content))
        reason = "length" if len(calls) == 1 or always_short else "stop"
        return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {
            "role": "assistant", "content": '{"total":10}'}}]})
    chat = APIChat(Settings(model="mock", api_base="https://unused.invalid/v1", max_new_tokens=64))
    with OpenAI(api_key="fake", http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        chat.client = client
        r = extract(load_pdf(samples / "invoice-credit.pdf"), load_schema("invoice"), chat)
    assert [c["max_tokens"] for c in calls] == [64, 128]
    assert r.diagnostics.parse_error == always_short and r.diagnostics.output_length


def test_configured_http_limits(monkeypatch):
    monkeypatch.setenv("MS_HTTP_TIMEOUT", "48")
    monkeypatch.setenv("MS_HTTP_RETRIES", "1")
    client = APIChat(Settings.from_env()).client
    assert client.timeout == 48 and client.max_retries == 1


def test_json_chatter_and_nested_object_boundaries():
    from document_extractor.llm import parse_json_object
    assert parse_json_object('In passage [1], the answer is {"id":"```"}') == {"id": "```"}
    for bad in ('[{"id":"inside"}]', '[{"id":"inside"}'):
        with pytest.raises(ValueError):
            parse_json_object(bad)
