"""Command-line interface.

    document-extractor extract FILE --schema schemas/invoice.yaml
    document-extractor ask FILE "When does the notice period start?"
    document-extractor batch DIR --schema invoice --out results.csv
    document-extractor serve
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from . import __version__
from .config import Settings
from .schema import load_schema, with_locale
from .pdf import NoTextLayerError


def _settings() -> Settings:
    settings = Settings.from_env()
    settings.validate()
    return settings


def cmd_extract(args: argparse.Namespace) -> int:
    from .pipeline import run_extract

    settings = _settings()
    result = run_extract(args.file, with_locale(load_schema(args.schema), args.date_order, args.decimal_comma), settings)
    text = json.dumps(result.to_json_dict(), indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from .pipeline import run_ask

    answer = run_ask(args.file, args.question, _settings())
    if args.json:
        print(json.dumps(answer.model_dump(), indent=2, ensure_ascii=False))
        return 0
    print(answer.answer)
    for c in answer.citations:
        snippet = " ".join(c.text.split())
        print(f"  [{c.n}] page {c.page}, box {[round(v, 1) for v in c.bbox]}: {snippet[:160]}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    from .pipeline import run_extract

    settings = _settings()
    files = sorted(Path(args.dir).glob(args.glob))
    if not files:
        print(f"no PDF files in {args.dir}", file=sys.stderr)
        return 1
    schema = with_locale(load_schema(args.schema), args.date_order, args.decimal_comma)
    out = Path(args.out)
    jsonl = args.jsonl or out.suffix.lower() == ".jsonl"
    results, rows = [], []
    for f in files:
        start = time.monotonic()
        record = {"file": f.name, "outcome": "ok", "error": None}
        row = {}
        try:
            r = run_extract(f, schema, settings)
            record.update(r.to_json_dict(), file=f.name)
            if r.diagnostics.parse_error:
                record.update(outcome="error", error=f"Invalid model JSON in windows {r.diagnostics.failed_windows}")
            for name, fv in r.fields.items():
                row[name] = json.dumps(fv.value, ensure_ascii=False) if fv.rows is not None else fv.value
                row[f"{name}_page"] = fv.source.page if fv.source else None
                row[f"{name}_status"] = fv.status
                if fv.rows is not None:
                    row[f"{name}_cells"] = json.dumps(record["fields"][name]["rows"], ensure_ascii=False)
            for name in ("checks", "issues", "diagnostics"):
                row[name] = json.dumps(record[name], ensure_ascii=False)
        except NoTextLayerError as exc:
            record.update(outcome="skipped-no-OCR", error=str(exc))
        except Exception as exc:
            record.update(outcome="error", error=f"{type(exc).__name__}: {exc}")
        record["duration_seconds"] = time.monotonic() - start
        results.append(record)
        rows.append({**row, **{k: record[k] for k in ("file", "outcome", "error", "duration_seconds")}})
        print(f"{f.name}: {record['outcome']}", file=sys.stderr)
    if jsonl:
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    elif out.suffix.lower() == ".csv":
        cols = ["file", "outcome", "error", "duration_seconds"]
        for field in schema.fields:
            cols.extend([field.name, f"{field.name}_page", f"{field.name}_status"])
            if field.items:
                cols.append(f"{field.name}_cells")
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols + ["issues", "checks", "diagnostics"])
            writer.writeheader()
            writer.writerows(rows)
    else:
        out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(results)} outcomes)", file=sys.stderr)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .webapp import launch

    launch(host=args.host, port=args.port, share=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="document-extractor", description="Turn PDF invoices and contracts into "
                                "structured fields, each linked to its source.")
    p.add_argument("--version", action="version", version=f"document-extractor {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("extract", help="extract schema fields from one PDF as JSON")
    e.add_argument("file")
    e.add_argument("--schema", required=True, help="schema YAML path, or 'invoice' / 'contract'")
    e.add_argument("--out", help="write JSON here instead of stdout")
    e.set_defaults(func=cmd_extract)

    a = sub.add_parser("ask", help="ask a question about one PDF; the answer cites passages")
    a.add_argument("file")
    a.add_argument("question")
    a.add_argument("--json", action="store_true", help="print the full answer as JSON")
    a.set_defaults(func=cmd_ask)

    b = sub.add_parser("batch", help="extract every PDF in a folder to one CSV or JSON file")
    b.add_argument("dir")
    b.add_argument("--schema", required=True)
    b.add_argument("--out", required=True, help="results.csv or results.json")
    b.add_argument("--glob", default="*.pdf", help="which files to read, e.g. 'invoice-*.pdf' (default: *.pdf)")
    b.add_argument("--jsonl", action="store_true", help="write one JSON outcome per line")
    for command in (e, b):
        command.add_argument("--date-order", choices=["DMY", "MDY"], help="override schema numeric date order")
        command.add_argument("--decimal-comma", action=argparse.BooleanOptionalAction, default=None,
                             help="override schema decimal-comma setting")
    b.set_defaults(func=cmd_batch)

    s = sub.add_parser("serve", help="start the local web demo (Gradio)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7860)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (NoTextLayerError, ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
