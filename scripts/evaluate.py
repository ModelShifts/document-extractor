"""Evaluate the configured backend. Add --qa for Q&A and --out run.json to save both reports."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from document_extractor.config import Settings
from document_extractor.metrics import Metrics, score_answer
from document_extractor.pipeline import run_ask, run_extract
from document_extractor.schema import load_schema, with_locale


ROOT = Path(__file__).resolve().parent.parent


def extraction_attempt(path: Path, settings: Settings, locale_run: str = "default") -> tuple[dict, Metrics]:
    start = time.perf_counter()
    record = {"file": path.name.removesuffix(".truth.json") + ".pdf", "error": None, "result": None, "locale_run": locale_run}
    metrics = Metrics()
    try:
        truth = json.loads(path.read_text())
        record["file"] = truth["file"]
        record["truth"] = truth
        schema = load_schema(truth["schema"])
        record["locale_hints"] = truth.get("schema_options", {})
        if locale_run == "hinted":
            schema = with_locale(schema, **record["locale_hints"])
        record["schema"] = schema.name
        record["schema_options"] = {"date_order": schema.date_order, "decimal_comma": schema.decimal_comma}
        result = None
        try:
            result = run_extract(path.with_name(truth["file"]), schema, settings)
            record["result"] = result.to_json_dict()
            if result.diagnostics.parse_error:
                record["error"] = f"Invalid model JSON in windows {result.diagnostics.failed_windows}"
        finally:
            metrics.score(truth, schema, result)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record.update(duration_seconds=time.perf_counter() - start, metrics=metrics.report())
    return record, metrics


def qa_attempt(folder: Path, question: dict, settings: Settings) -> dict:
    start = time.perf_counter()
    record = {**question, "error": None, "result": None}
    try:
        answer = run_ask(folder / question["file"], question["question"], settings)
        record["result"] = answer.model_dump()
        scores = score_answer(answer.answer, [c.page for c in answer.citations], question)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        scores = {"answer_correct": False, "page_correct": False, "joint_correct": False}
    return {**record, **scores, "duration_seconds": time.perf_counter() - start}


def markdown(report: dict) -> str:
    def cell(value) -> str:
        return " ".join(str(value).splitlines()).replace("|", "\\|")

    def scores(counts: dict) -> str:
        return (f"{counts['correct']}/{counts['expected']} | {counts['located']}/{counts['location_expected']} | "
                f"{counts['null_correct']}/{counts['null_expected']}")

    meta = report["metadata"]
    lines = [f"Backend `{meta['backend']}` · Model `{meta['model']}` · Run {meta['run_date']} · "
             f"Git `{meta['git_sha']}` · Host CPUs {meta['cpu_count']} · "
             f"Server threads {meta['server_threads'] or 'unreported'}",
             "", "| Sample | Locale | Targets | Correct | Value + location | Null abstention | Bbox coverage | Seconds | Error |",
             "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for attempt in report["attempts"]:
        for kind in ("scalars", "line_item_cells"):
            c = attempt["metrics"][kind]
            lines.append(f"| {cell(attempt['file'])} | {attempt['locale_run']} | {kind} | {scores(c)} | "
                         f"{c['location_expected']}/{c['non_null_expected']} | "
                         f"{attempt['duration_seconds']:.3f} | {cell(attempt['error'] or '')} |")
    metrics = report["metrics"]
    lines.extend(["", "| Field (default locale) | Correct | Value + location | Null abstention |",
                  "|---|---:|---:|---:|"])
    lines.extend(f"| {name} | {scores(c)} |" for name, c in metrics["per_field"].items())
    rows = metrics["line_items"]
    f1 = "n/a" if rows["f1"] is None else f"{rows['f1']:.3f}"
    lines.extend(["", f"Line-item row F1 {f1} ({rows['matched']} matched, {rows['predicted']} predicted, "
                  f"{rows['expected']} expected).",
                  "", "| Failed validation check | Count |", "|---|---:|"])
    flags = metrics["validation_flags"]
    lines.extend(f"| {rule} | {count} |" for rule, count in sorted(flags.items()))
    if not flags:
        lines.append("| All | 0 |")
    lines.extend(["", "| Locale | Targets | Correct | Value + location | Null abstention | Bbox coverage |",
                  "|---|---|---:|---:|---:|---:|"])
    for locale, group in report["metrics_by_locale"].items():
        for kind in ("scalars", "line_item_cells"):
            counts = group[kind]
            lines.append(f"| {locale} | {kind} | {scores(counts)} | "
                         f"{counts['location_expected']}/{counts['non_null_expected']} |")
    if report["qa"]:
        lines.extend(["", "| Sample | Question | Answer correct | Cited page correct | Both | Seconds | Error |",
                      "|---|---|---|---|---|---:|---|"])
        for q in report["qa"]:
            lines.append(f"| {cell(q['file'])} | {cell(q['question'])} | {q['answer_correct']} | {q['page_correct']} | "
                         f"{q['joint_correct']} | {q['duration_seconds']:.3f} | {cell(q['error'] or '')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path, default=ROOT / "samples")
    ap.add_argument("--out", type=Path, help="save JSON and a sibling .md report")
    ap.add_argument("--qa", action="store_true", help="also evaluate questions from the samples directory's qa.json")
    ap.add_argument("--window-chars", type=int, help="override MS_WINDOW_CHARS for this run")
    args = ap.parse_args(argv)
    if args.out and args.out.suffix.lower() == ".md":
        ap.error("--out names the JSON file; use a path distinct from the .md report")
    settings = Settings.from_env()
    if args.window_chars is not None:
        settings.window_chars = args.window_chars
    settings.validate()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    metadata = {"run_date": datetime.now(timezone.utc).isoformat(),
                "window_chars": settings.window_chars, "max_new_tokens": settings.max_new_tokens,
                "server_threads": os.environ.get("MS_EVAL_SERVER_THREADS"), "git_sha": sha.stdout.strip() or None, "backend": settings.backend,
                "model": settings.model_name, "cpu_count": os.cpu_count()}
    attempts, metrics, hinted = [], Metrics(), Metrics()
    has_hints = False
    for path in sorted(args.samples.glob("*.truth.json")):
        attempt, scores = extraction_attempt(path, settings)
        attempts.append(attempt)
        metrics.merge(scores)
        if any(attempt["schema_options"].get(k) != v for k, v in attempt.get("locale_hints", {}).items()):
            has_hints = True
            attempt, scores = extraction_attempt(path, settings, "hinted")
            attempts.append(attempt)
        hinted.merge(scores)
    questions = json.loads((args.samples / "qa.json").read_text()) if args.qa else []
    qa = [qa_attempt(args.samples, question, settings) for question in questions]
    by_locale = {"default": metrics.report()}
    if has_hints:
        by_locale["hinted"] = hinted.report()
    report = {"metrics_by_locale": by_locale, "metadata": metadata, "attempts": attempts, "metrics": metrics.report(), "qa": qa,
              "qa_totals": {key: sum(q[key] for q in qa) for key in ("answer_correct", "page_correct", "joint_correct")}
              | {"expected": len(qa)}}
    table = markdown(report)
    print(table, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        args.out.with_suffix(".md").write_text(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
