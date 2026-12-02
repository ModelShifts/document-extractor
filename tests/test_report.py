import base64
import json
from html.parser import HTMLParser
from pathlib import Path

from conftest import truth


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []
        self.anchors = set()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "src" in attrs:
            self.sources.append(attrs["src"])
        if "id" in attrs:
            assert attrs["id"] not in self.targets
            self.targets.add(attrs["id"])
        if "href" in attrs:
            assert attrs["href"].startswith("#")
            self.anchors.add(attrs["href"][1:])


def test_report_is_self_contained_and_shows_saved_failures(samples, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_report
    meta = {"run_date": "2026-12-01", "backend": "mock-backend", "model": "mock-model"}
    annotation = truth("invoice-credit")
    loc = annotation["locations"]["total"]
    fields = {"total": {"value": 123, "status": "verified", "source": {**loc, "text": "123"}}}
    metrics = {"per_field": {"total": {"expected": 1, "correct": 0, "location_expected": 1, "located": 0}}}
    record = {"file": annotation["file"], "result": {"fields": fields, "issues": [{"rule": "invoice_total",
              "message": "Sum differs"}]}, "metrics": metrics, "locale_run": "default"}
    qa = {"file": annotation["file"], "question": "Which reference?", "joint_correct": False,
          "result": {"answer": "Sample [1]", "citations": [{**loc, "n": 1, "text": "Cited passage"}]}}
    data = {"metadata": meta, "metrics": metrics, "attempts": [record, {**record, "locale_run": "hinted"},
            {"file": "absent.pdf", "result": None, "error": "Bad <script>input</script>"}], "qa": [qa]}
    source, dest = tmp_path / "run.json", tmp_path / "report" / "index.html"
    source.write_text(json.dumps(data))
    assert build_report.main([str(source), "--samples", str(samples), "--out", str(dest)]) == 0
    html = dest.read_text()
    parser = Assets()
    parser.feed(html)
    assert parser.anchors <= parser.targets
    assert len(parser.sources) == 1
    uri, encoded = parser.sources[0].split(",")
    assert uri == "data:image/png;base64" and base64.b64decode(encoded).startswith(b"\x89PNG")
    for term in ("PRECOMPUTED", *meta.values(), "Cited passage", "Sum differs", "verified", "default", "hinted",
                 "Scalar fields", "Line-item cells", "Bbox coverage", "Null abstention", "Value + location",
                 "Line items", "123", "Bad &lt;script&gt;input", "Failures", "predicted", "expected"):
        assert term in html
    assert "<script>input" not in html
    assert "<style>" in html and "<script>" in html
    assert all(s not in html for s in ("http://", "https://", "@import", "fetch("))


def test_previous_result_list_reports_metadata_limits(samples, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_report
    result = {"file": "invoice-us.pdf", "backend": "mock", "model": "legacy-model", "schema": "invoice",
              "fields": {"total": {"value": 100, "raw": "100", "source": None}}}
    saved = tmp_path / "old.json"
    saved.write_text(json.dumps([result]))
    target = tmp_path / "index.html"
    build_report.main([str(saved), "--samples", str(samples), "--out", str(target)])
    html = target.read_text()
    assert "legacy-model" in html and "run date unavailable" in html
    assert "value misses" in html and "saved fields only" in html
