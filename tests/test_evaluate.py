import json
import shutil
from pathlib import Path

import pytest

from document_extractor.models import Answer, Citation, ExtractionResult, FieldValue, ScalarValue, Source
from document_extractor.schema import load_schema

from conftest import truth


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate
    return evaluate


def test_iou_value_and_page_required(evaluation):
    from document_extractor.metrics import Counts, iou
    from document_extractor.schema import FieldSpec

    loc = {"page": 3, "bbox": [0, 0, 20, 10]}
    assert iou(loc["bbox"], (0, 0, 10, 10)) == 0.5
    assert iou(loc["bbox"], (20, 10, 30, 20)) == 0
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0
    counts = Counts()
    for page, box, value in [(3, [0, 0, 10, 10], 500), (1, loc["bbox"], 500),
                             (3, [0, 0, 9, 10], 500), (3, loc["bbox"], 499)]:
        fv = FieldValue(value=value, source=Source(page=page, bbox=box, text=str(value)), status="verified")
        counts.score(fv, 500, FieldSpec("total", "number", ""), loc, True)
    assert (counts.correct, counts.expected) == (3, 4)
    assert (counts.located, counts.location_expected) == (1, 4)


def test_metrics_count_nulls_and_duplicate_rows(evaluation):
    spec = load_schema("invoice")
    annotation = truth("invoice-credit")
    rows = annotation["fields"]["line_items"]
    predicted = [rows[1], rows[0], rows[0]]
    cells = [{k: ScalarValue(value=v, status="ungrounded") for k, v in row.items()} for row in predicted]
    fields = {"due_date": FieldValue(), "line_items": FieldValue(value=predicted, rows=cells)}
    result = ExtractionResult(file=annotation["file"], schema="invoice", model="fake", backend="api", fields=fields)
    metrics = evaluation.Metrics()
    metrics.score(annotation, spec, result)
    assert metrics.report()["line_items"] == {"expected": 2, "predicted": 3, "matched": 2, "f1": 0.8}
    due = metrics.per_field["due_date"]
    assert due.null_correct == due.null_expected == due.correct == 1
    assert metrics.per_field["line_items.description"].correct == 2
    # Neither model failures nor unparseable date values earn abstention credit.
    result.diagnostics.parse_error = True
    metrics.score(annotation, spec, result)
    result.diagnostics.parse_error = False
    result.fields["due_date"] = FieldValue(raw="nonsense", status="ungrounded")
    metrics.score(annotation, spec, result)
    metrics.score(annotation, spec, None)
    assert due.null_correct == 1 and due.null_expected == 4
    assert metrics.rows["expected"] == 8


def test_qa_scoring_ignores_citation_numbers_and_requires_page(evaluation):
    question = {"answers": ["4", "four"], "page": 2}
    assert evaluation.score_answer("Four trays [1].", {2}, question)["joint_correct"]
    assert not evaluation.score_answer("Four trays [1].", {1}, question)["joint_correct"]
    for answer in ("14 trays", "4.5 trays", "4,000 trays", "Trays [4]."):
        assert not evaluation.score_answer(answer, {2}, question)["answer_correct"]


def test_evaluation_records_all_attempts(evaluation, samples, fake_llm, monkeypatch, tmp_path):
    from document_extractor import pipeline
    for name in ("invoice-credit", "invoice-noisy"):
        for ext in ("truth.json", "pdf"):
            shutil.copy(samples / f"{name}.{ext}", tmp_path)
    monkeypatch.setenv("MS_BACKEND", "api")
    monkeypatch.setenv("MS_API_BASE", "https://unused.invalid")
    monkeypatch.setenv("MS_MODEL", "fake")
    monkeypatch.setenv("MS_VISION_MODEL", "")
    raw = {**truth("invoice-credit")["fields"], "currency": "QQQ"}
    monkeypatch.setattr(pipeline, "get_llm", lambda settings: fake_llm(json.dumps(raw)))
    q = {"file": "invoice-credit.pdf", "question": "Which currency?", "answers": ["SGD"], "page": 1}
    (tmp_path / "qa.json").write_text(json.dumps([q, {**q, "file": "invoice-noisy.pdf"}]))

    def run_ask(path, question, settings):
        if "noisy" in path.name:
            raise RuntimeError("OCR failed")
        return Answer(question=question, answer="SGD [1].", backend="api", model="fake", retriever="bm25",
                      citations=[Citation(n=1, page=1, bbox=(0, 0, 100, 10), text="Currency SGD")])

    monkeypatch.setattr(evaluation, "run_ask", run_ask)
    out = tmp_path / "report.json"
    assert evaluation.main(["--samples", str(tmp_path), "--qa", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    ok, failed = report["attempts"]
    assert ok["result"]["fields"]["due_date"]["value"] is None
    assert ok["error"] is None and "no text layer" in failed["error"]
    assert failed["result"] is None and failed["duration_seconds"] > 0
    assert report["metrics"]["per_field"]["total"]["expected"] == 2
    assert report["metrics"]["validation_flags"] == {"currency": 1}
    assert report["qa_totals"] == {"answer_correct": 1, "page_correct": 1, "joint_correct": 1, "expected": 2}
    assert report["qa"][1]["duration_seconds"] > 0 and "OCR failed" in report["qa"][1]["error"]
    assert {"git_sha", "backend", "model", "cpu_count"} <= report["metadata"].keys()
    md = out.with_suffix(".md").read_text()
    assert "no text layer" in md and "Line-item row F1" in md and "| total |" in md
