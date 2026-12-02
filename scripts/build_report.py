"""Build an offline HTML evidence report from saved evaluate.py output."""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections import defaultdict
from dataclasses import fields
from html import escape
from pathlib import Path

import pypdfium2 as pdfium

from document_extractor.metrics import Counts, Metrics, match_rows
from document_extractor.models import ExtractionResult, ScalarValue
from document_extractor.schema import FieldSpec, load_schema

ROOT = Path(__file__).resolve().parents[1]
CSS = """
*{box-sizing:border-box}html{scroll-padding-top:1rem}body{margin:auto;max-width:1450px;padding:2rem clamp(1rem,4vw,4rem);
font:15px/1.5 system-ui,sans-serif;color:#272b28;background:#f7f6f1}h1,h2,h3{font-family:Georgia,serif;font-weight:500}
h1{font-size:2.5rem;margin:.4rem 0}h2{font-size:1.6rem;overflow-wrap:anywhere}h3{font-size:1.2rem}
header,.document{border-top:2px solid #473d34;margin:2rem 0;padding-top:1rem}.banner{background:#f2e8d5;padding:.8rem 1rem}
table{border-collapse:collapse;width:100%;margin-bottom:1rem;font-size:.88rem}th,td{padding:.45rem .6rem;text-align:left;
vertical-align:top;border-bottom:1px solid #d9d8d0}thead{background:#edeae0}a{color:#80432e}summary,label,select{cursor:pointer}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:1.25rem}.scroll{overflow:auto}
.page{position:relative;box-shadow:0 2px 8px #0002}.page img{display:block;width:100%;height:auto}
.box{position:absolute;border:2px solid #116b88;background:#137ba91c;min-width:3px;min-height:3px}
.box.expected{border:2px dashed #aa4c19;background:transparent;outline:1px solid white;outline-offset:1px}
.box.citation{border-color:#a97c03}.box:hover,.box:focus,.box:target,.box.active{background:#ffdc4880;outline:3px solid #131c20;z-index:2}
.hide-predicted .box.predicted,.hide-expected .box.expected{display:none}
.badge{display:inline-block;border-radius:10px;background:#e8e7e2;padding:.05rem .48rem;font-size:.8rem}
.verified{background:#d9e9df}.ungrounded,.error{background:#f7ded6}.ambiguous{background:#faedc4}
.target:target,.target.active{background:#fff2c6}.muted,small{color:#535c55}.error{padding:.6rem;overflow-wrap:anywhere}
.tools{display:flex;gap:1rem;align-items:center;flex-wrap:wrap;margin:1rem 0}.tools label{white-space:nowrap}
[hidden]{display:none!important}figure{margin:0 0 1rem}figcaption{font-size:.8rem;margin:.4rem 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere}.docnav{columns:2}blockquote{border-left:2px solid #b58f45;padding-left:.8rem}
@media(max-width:850px){.layout{grid-template-columns:1fr}.docnav{columns:1}}
"""
JS = """
function showRun(doc, run) {
  doc.querySelectorAll('[data-run]').forEach(node => node.hidden = node.dataset.run !== run);
}
document.querySelectorAll('.document').forEach(doc => {
  const select = doc.querySelector('select');
  if(select){showRun(doc, select.value);select.onchange = () => showRun(doc, select.value);}
  doc.querySelectorAll('input[data-layer]').forEach(input => input.onchange = () =>
    doc.classList.toggle('hide-' + input.dataset.layer, !input.checked));
});
document.addEventListener('click', e => {
  const link = e.target.closest('a[data-field]');
  if(!link) return;
  document.querySelectorAll('.active').forEach(node => node.classList.remove('active'));
  document.querySelectorAll('[data-field]').forEach(node => {
    if(node.dataset.field === link.dataset.field) node.classList.add('active');
  });
});
"""


def h(value):
    return escape(str(value), quote=True)


def table(headers, rows):
    return ("<div class='scroll'><table><thead><tr>" + "".join(f"<th>{h(c)}</th>" for c in headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
                                                for row in rows) + "</tbody></table></div>")


def groups(metrics):
    """Round 1 saved per-field counts, before separate denominators existed."""
    if "scalars" in metrics and "line_item_cells" in metrics:
        return metrics["scalars"], metrics["line_item_cells"]
    scalars, cells = Counts(), Counts()
    for name, values in metrics.get("per_field", {}).items():
        counts = Counts(**{f.name: values.get(f.name, 0) for f in fields(Counts)})
        (cells if "." in name else scalars).add(counts)
    return scalars.report(), cells.report()


def results_table(report):
    by_locale = report.get("metrics_by_locale", {"As recorded": report.get("metrics", {})})
    rows = []
    for locale, metrics in by_locale.items():
        for title, c in zip(("Scalar fields", "Line-item cells"), groups(metrics)):
            rows.append([h(locale), title, f"{c['correct']} / {c['expected']}",
                         f"{c['location_expected']} / {c['expected'] - c['null_expected']}",
                         f"{c['null_correct']} / {c['null_expected']}", f"{c['located']} / {c['location_expected']}"])
    return table(["Locale run", "Targets", "Value correct", "Bbox coverage", "Null abstention", "Value + location"], rows)


def failures(attempt):
    if attempt.get("error"):
        yield attempt["error"]
    for name, c in attempt.get("metrics", {}).get("per_field", {}).items():
        misses = c["expected"] - c["correct"]
        location = c.get("location_expected", 0) - c.get("located", 0)
        if misses or location:
            yield f"{name} · {misses} value misses, {location} value + location misses"
    rows = attempt.get("metrics", {}).get("line_items", {})
    if rows and (rows["matched"] != rows["expected"] or rows["matched"] != rows["predicted"]):
        yield f"Rows · {rows['matched']} matched, {rows['expected']} expected, {rows['predicted']} predicted"
    for issue in (attempt.get("result") or {}).get("issues", []):
        yield f"{issue['rule']} · {issue['message']}"


def page_gallery(path, boxes):
    if not path.is_file():
        return "<p>Page images unavailable. Supply the matching PDF with --samples.</p>"
    figures = []
    try:
        with pdfium.PdfDocument(path) as pdf:
            for number, page in enumerate(pdf, 1):
                width, height = page.get_size()
                buffer = io.BytesIO()
                page.render(scale=1.4).to_pil().convert("RGB").save(buffer, format="PNG")
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                overlays = []
                for key, layer, loc, label, run in boxes:
                    if loc["page"] != number:
                        continue
                    x, y, right, bottom = loc["bbox"]
                    style = (f"left:{100*x/width:.4f}%;top:{100*y/height:.4f}%;"
                             f"width:{100*(right-x)/width:.4f}%;height:{100*(bottom-y)/height:.4f}%")
                    variant = f' data-run="{run}"' if run is not None else ""
                    title = h(f"{layer} · {label} · page {number}")
                    overlays.append(f'<a id="{key}-{layer}" href="#{key}" data-field="{key}"{variant} '
                                    f'class="box {layer}" style="{style}" title="{title}" aria-label="{title}"></a>')
                figures.append(f'<figure><figcaption>Page {number}</figcaption><div class="page">'
                               f'<img alt="Page {number} of {h(path.name)}" src="data:image/png;base64,{encoded}">'
                               + "".join(overlays) + "</div></figure>")
                page.close()
    except pdfium.PdfiumError as exc:
        figures.append(f"<p class='error'>Page rendering failed · {h(exc)}</p>")
    return "".join(figures)


def box_link(key, layer, location, label, run, boxes):
    if not location:
        return ""
    if boxes is None:
        return f"{layer} p.{int(location['page'])} (image unavailable)"
    boxes.append((key, layer, location, label, run))
    return f'<a href="#{key}-{layer}" data-field="{key}">{layer} p.{int(location["page"])}</a>'


def evidence_panel(attempt, truth, boxes, prefix, run):
    r = attempt.get("result") or {}
    predicted, expected = r.get("fields", {}), truth.get("fields", {})
    locations = truth.get("locations", {})
    scalar_rows, arrays = [], []
    sequence = 0

    def cell(name, pred, want, annotated, loc):
        nonlocal sequence
        sequence += 1
        key = f"{prefix}-f{sequence}"
        status = pred.get("status") or ScalarValue.model_validate(pred).status
        src = pred.get("source")
        links = " · ".join(filter(None, (box_link(key, layer, location, name, run, boxes)
                                         for layer, location in (("predicted", src), ("expected", loc)))))
        value = h(json.dumps(pred.get("value"), ensure_ascii=False)) if pred.get("value") is not None else "—"
        if pred.get("provided") is False:
            value += " (omitted)"
        elif pred.get("provided") and pred.get("raw") is None and pred.get("value") is None:
            value = "null"
        expected_text = h(json.dumps(want, ensure_ascii=False)) if annotated else "unannotated"
        return (f'<div id="{key}" data-field="{key}" class="target"><b>{value}</b> '
                f'<span class="badge {h(status)}">{h(status)}</span><br>'
                f'<small>Expected {expected_text}</small><br>{links}'
                + (f'<br><small>{h(src["text"])}</small>' if src and src.get("text") else "") + '</div>')

    for name in dict.fromkeys([*expected, *predicted]):
        pred, want = predicted.get(name, {}), expected.get(name)
        if isinstance(want, list) or pred.get("rows") is not None:
            expected_rows, predicted_rows = want or [], pred.get("rows") or []
            columns = list(dict.fromkeys(k for row in [*expected_rows, *predicted_rows] for k in row))
            specs = []
            for k in columns:
                example = next((row[k] for row in expected_rows if row.get(k) is not None), None)
                specs.append(FieldSpec(k, "number" if isinstance(example, (int, float)) else "string", ""))
            evidence = [{k: ScalarValue.model_validate(v) for k, v in row.items()} for row in predicted_rows]
            diag = r.get("diagnostics", {})
            aligned = match_rows(FieldSpec(name, "array", "", specs), evidence, expected_rows,
                                 locations.get(name, []), not (diag.get("truncated") or diag.get("parse_error")))
            pairs = [(i, aligned[i][0] if i in aligned else None) for i in range(len(expected_rows))]
            used = {j for _, j in pairs}
            pairs.extend((None, j) for j in range(len(predicted_rows)) if j not in used)
            rows = []
            for i, j in pairs:
                row = predicted_rows[j] if j is not None else {}
                target = expected_rows[i] if i is not None else {}
                annotated = locations.get(name, [])
                locs = annotated[i] if i is not None and i < len(annotated) else {}
                label = f"Expected {i+1}" if i is not None else "Extra prediction"
                if j is not None:
                    label += f" · predicted {j+1}"
                rows.append([label, *(cell(f"{name} · {label} · {k}", row.get(k, {}), target.get(k), k in target,
                                           locs.get(k)) for k in columns)])
            arrays.append(f"<h3>Line items · {h(name)}</h3>" + table(["Row", *columns], rows))
        else:
            scalar_rows.append([h(name), cell(name, pred, want, name in expected, locations.get(name))])
    notes = list(failures(attempt))
    panel = "<h3>Failures</h3>" + ("<ul>" + "".join(f"<li>{h(n)}</li>" for n in notes) + "</ul>"
                                    if notes else "<p>No failures recorded.</p>")
    if attempt.get("schema_options"):
        panel += f"<p>Locale options · {h(json.dumps(attempt['schema_options']))}</p>"
    panel += table(["Scalar fields", "Value and evidence"], scalar_rows) + "".join(arrays)
    if r.get("diagnostics"):
        panel += f"<details><summary>Diagnostics</summary><pre>{h(json.dumps(r['diagnostics'], indent=2))}</pre></details>"
    return panel


def document(name, attempts, questions, samples, key):
    # Only resolve sample filenames inside the selected sample directory.
    pdf = samples / Path(name).name
    sidecar = pdf.with_suffix(".truth.json")
    boxes = [] if pdf.is_file() else None
    panels, options = [], []
    for run, attempt in enumerate(attempts):
        label = h(attempt.get("locale_run", "As recorded"))
        options.append(f'<option value="{run}">{label}</option>')
        truth = attempt.get("truth")
        annotation_error = ""
        if truth is None:
            try:
                truth = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            except (OSError, ValueError) as exc:
                truth = {}
                annotation_error = f"<p class='error'>Cannot read truth annotation · {h(exc)}</p>"
        panel = evidence_panel(attempt, truth, boxes, f"{key}-r{run}", run)
        panels.append(f'<section data-run="{run}"><h3>{label} run</h3>{annotation_error}{panel}</section>')
    qa = []
    for i, q in enumerate(questions):
        a = q.get("result") or {}
        grade = "Passed" if q.get("joint_correct") else "Failed"
        qa.append(f"<h4>{h(q['question'])}</h4><p>{grade} · {h(q.get('error') or a.get('answer', ''))}</p>")
        for j, c in enumerate(a.get("citations", [])):
            cite = f"{key}-q{i}-c{j}"
            link = box_link(cite, "citation", c, q["question"], None, boxes)
            qa.append(f'<blockquote id="{cite}" data-field="{cite}">[{h(c["n"])}] {h(c["text"])} · {link}</blockquote>')
    selector = '<label>Locale run <select>' + "".join(options) + "</select></label>" if len(options) > 1 else ""
    tools = (selector + '<label><input type="checkbox" data-layer="predicted" checked> Predicted (solid)</label>'
             '<label><input type="checkbox" data-layer="expected" checked> Expected (dashed)</label>')
    return (f'<section class="document" id="{key}"><h2>{h(name)}</h2><div class="tools">{tools}</div>'
            f'<div class="layout"><div>{"".join(panels)}' + ("<h3>Q&amp;A</h3>" + "".join(qa) if qa else "")
            + "</div><div>" + page_gallery(pdf, boxes) + "</div></div></section>")


def read_report(path, samples):
    saved = json.loads(path.read_text())
    if not isinstance(saved, list):
        return saved
    # Before attempt records, --out contained only successful extraction objects.
    # Score the fields that actually existed in each saved result.
    attempts, total = [], Metrics()
    for data in saved:
        result = ExtractionResult.model_validate(data)
        attempt = {"file": result.file, "result": result.to_json_dict(), "locale_run": "Legacy"}
        sidecar = (samples / Path(result.file).name).with_suffix(".truth.json")
        try:
            annotation = json.loads(sidecar.read_text())
            fields = {k: v for k, v in annotation["fields"].items() if k in result.fields}
            attempt["truth"] = {**annotation, "fields": fields}
            metrics = Metrics()
            metrics.score(attempt["truth"], load_schema(result.schema_name), result)
            attempt["metrics"] = metrics.report()
            total.merge(metrics)
        except (ValueError, FileNotFoundError) as exc:
            attempt["error"] = f"Cannot score saved fields: {exc}"
        attempts.append(attempt)
    metadata = {k: ", ".join(sorted({r[k] for r in saved})) or "unrecorded" for k in ("backend", "model")}
    return {"metadata": metadata, "attempts": attempts, "metrics": total.report(), "qa": [],
            "note": "Legacy export · rescored saved fields only. The original list omitted failed attempts and run date."}


def build(paths, samples, out):
    contents = []
    for index, path in enumerate(paths):
        report = read_report(path, samples)
        meta = report["metadata"]
        stamp = meta.get("run_date") or "run date unavailable in saved metadata"
        contents.append(f"<header><h2>{h(path.name)}</h2><p class='banner'><b>PRECOMPUTED</b> · "
                        f"{h(meta['backend'])} / {h(meta['model'])} · {h(stamp)}</p></header>" + results_table(report))
        if report.get("note"):
            contents.append(f"<p>{h(report['note'])}</p>")
        attempts, questions = defaultdict(list), defaultdict(list)
        for a in report["attempts"]:
            attempts[a["file"]].append(a)
        for q in report.get("qa", []):
            questions[q["file"]].append(q)
        documents, nav = [], []
        for i, name in enumerate(dict.fromkeys([*attempts, *questions])):
            key = f"run{index}-doc{i}"
            failing = any(any(failures(a)) for a in attempts[name]) or any(not q.get("joint_correct") for q in questions[name])
            nav.append(f'<li><a href="#{key}">{h(name)}</a>' + (" · failures" if failing else "") + "</li>")
            documents.append(document(name, attempts[name], questions[name], samples, key))
        contents.append('<nav><ul class="docnav">' + "".join(nav) + "</ul></nav>" + "".join(documents))
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>Document extraction · Evaluation</title>'
            f"<style>{CSS}</style><body><main><small>MODELSHIFTS</small><h1>Document extraction evaluation</h1>"
            + "".join(contents) + f"</main><script>{JS}</script></body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*", help="saved evaluation JSON files (default: eval/*.json)")
    parser.add_argument("--samples", type=Path, default=ROOT / "samples")
    parser.add_argument("--out", type=Path, default=ROOT / "report/index.html")
    args = parser.parse_args(argv)
    paths = args.runs or sorted((ROOT / "eval").glob("*.json"))
    if not paths:
        parser.error("supply an evaluation JSON or place one in eval/")
    build(paths, args.samples, args.out)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
