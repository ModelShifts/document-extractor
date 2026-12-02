from document_extractor.ocr import parse_vision_lines, split_line


def test_split_line_shares_box():
    words = split_line("Total SGD 5,689.11", (100, 10, 280, 22), page=1)
    assert [w.text for w in words] == ["Total", "SGD", "5,689.11"]
    assert words[0].bbox[0] == 100 and abs(words[-1].bbox[2] - 280) < 1e-6
    assert all(w.bbox[1] == 10 and w.bbox[3] == 22 for w in words)


def test_parse_vision_lines_scales_to_points():
    content = 'Sure: [{"text": "Invoice No. AES-5120", "box": [100, 200, 400, 220]}]'
    words = parse_vision_lines(content, size=(1190, 1684), page=1, scale=2.0)
    assert words[0].text == "Invoice" and words[-1].text == "AES-5120"
    assert abs(words[0].bbox[0] - 59.5) < 0.01  # 100/1000 * 595 pt


def test_draw_document_marks_boxes(samples):
    from document_extractor.webapp import draw_document

    plain = draw_document(samples / "invoice-placeholder-two-page.pdf", [])
    marked = draw_document(samples / "invoice-placeholder-two-page.pdf", [(2, (300, 300, 400, 320), "1", "field")])
    assert plain.size == marked.size and plain.height > plain.width  # two pages stacked
    assert plain.tobytes() != marked.tobytes()


def test_demo_callbacks_and_cache_only(samples, tmp_path, monkeypatch):
    import base64
    import json
    import pytest
    pytest.importorskip("gradio")
    from document_extractor import webapp
    from document_extractor.config import Settings
    from document_extractor.models import ExtractionResult, FieldValue
    settings = Settings(cache_dir=str(tmp_path / "cache"))
    sample = samples / "invoice-three-page.pdf"
    cached = ExtractionResult(file=sample.name, schema="invoice", backend="mock", model="test",
                              fields={"total": FieldValue(value=10, status="ungrounded")})
    monkeypatch.setattr(webapp, "run_extract", lambda *args: cached)
    monkeypatch.delenv("MS_DEMO_PRECOMPUTED", raising=False)
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    def handlers():
        demo = webapp.build_app(settings)
        return {fn.fn.__name__: fn.fn for fn in demo.fns.values()}
    args = [str(sample), "invoice", "Schema default", "Schema default", 1]
    live = handlers()
    output = live["do_extract"](*args)
    assert output[1].height > 500 and "ungrounded" in output[0]
    assert json.loads(base64.b64decode(output[5].split("base64,")[1].split('"')[0])) == cached.to_json_dict()
    assert live["view"](str(sample), 2, output[3], None)
    monkeypatch.setenv("MS_DEMO_PRECOMPUTED", "1")
    monkeypatch.setattr(webapp, "run_extract", lambda *args: pytest.fail("model called"))
    monkeypatch.setattr(webapp, "run_ask", lambda *args: pytest.fail("model called"))
    readonly = handlers()
    output = readonly["do_extract"](*args)
    assert "Precomputed" in output[2] and "Validation issues" in output[4]
    assert "No precomputed" in readonly["do_extract"](*args[:2], "MDY", *args[3:])[2]
    assert "No precomputed" in readonly["do_ask"](str(sample), "Unknown?", output[3], 1)[0]


def test_vision_uses_shared_timeout_and_retry_policy(monkeypatch):
    import httpx
    from openai import OpenAI
    from PIL import Image
    from document_extractor import llm
    from document_extractor.config import Settings
    calls = []

    def respond(request):
        calls.append(request.extensions["timeout"]["read"])
        if len(calls) == 1:
            return httpx.Response(503, headers={"retry-after-ms": "1"})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "role": "assistant", "content": '[{"text":"Scan","box":[0,0,100,30]}]'}}]})

    def client(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr("openai.OpenAI", client)
    monkeypatch.setattr(llm, "_CACHE", {})
    s = Settings(backend="api", model="mock", vision_model="mock-vision", api_base="https://unused.invalid",
                 http_timeout=17, http_retries=1)
    ocr = llm.get_ocr(s)
    assert ocr.recognise(Image.new("RGB", (10, 10)), 1, 1)[0].text == "Scan"
    assert calls == [17, 17]


def test_demo_shows_table_rows_and_individual_cell_boxes(samples, fake_llm):
    import json
    from conftest import truth
    from document_extractor.extract import extract
    from document_extractor.pdf import load_pdf
    from document_extractor.schema import load_schema
    from document_extractor.webapp import evidence_html, field_boxes
    row = truth("invoice-credit")["fields"]["line_items"][0]
    r = extract(load_pdf(samples/"invoice-credit.pdf"), load_schema("invoice"),
                fake_llm(json.dumps({"line_items": [row]})))
    html = evidence_html(r)
    assert "<th>quantity</th>" in html and "<th>unit_price</th>" in html
    assert "<th>Row</th>" in html and len(field_boxes(r)) == 4


def test_readonly_old_fallback_citation_is_not_served(samples, tmp_path):
    from document_extractor.config import Settings
    from document_extractor.webapp import DemoResults
    service = DemoResults(Settings(cache_dir=str(tmp_path)), readonly=True)
    path = samples/"invoice-us.pdf"
    q = "Which currency?"
    data = {"question": q, "answer": "USD [99]", "citations": [{"n": 1, "text": "Passage", "page": 1,
            "bbox": [0, 0, 1, 1]}], "model": "mock", "backend": "api", "retriever": "bm25"}
    service.cache.put(path, "ask", q, service.settings, data)
    a = service.ask(path, q)
    assert a.answer == "Not found in the document." and a.citations == []
