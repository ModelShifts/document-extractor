"""Local web demo (Gradio): pick or upload a PDF, extract fields, see sources, ask questions."""

from __future__ import annotations

import base64
import json
import os
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import __version__
from .config import Settings
from .models import Answer, ExtractionResult
from .pdf import EmptyPDFError, PDFInputError, NoTextLayerError, render_page
from .qa import cited_numbers
from .schema import load_schema, schema_names, with_locale
from .pipeline import ResultCache, run_ask, run_extract

import pypdfium2 as pdfium

RENDER_SCALE = 1.6
FIELD_COLOUR = (138, 58, 36)  # rust
CITE_COLOUR = (28, 26, 23)  # ink
CITE_FILL = (231, 196, 92, 90)  # soft amber
PAGE_GAP = 18


def samples_dir() -> Path:
    for d in (Path.cwd() / "samples", Path(__file__).resolve().parents[2] / "samples"):
        if d.is_dir():
            return d
    return Path.cwd() / "samples"


def list_samples() -> list[str]:
    return sorted(p.name for p in samples_dir().glob("*.pdf"))


def guess_schema(path: str | Path) -> str:
    truth = Path(path).with_suffix(".truth.json")
    if truth.exists():
        return json.loads(truth.read_text())["schema"]
    return "contract" if "contract" in Path(path).name.lower() or "agreement" in Path(path).name.lower() else "invoice"


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_document(path: str | Path, boxes: list[tuple[int, tuple, str, str]],
                  page_number: int | None = None) -> Image.Image:
    """Render all pages stacked vertically with highlighted boxes.

    ``boxes``: (page, bbox in points, label, kind) where kind is ``field`` or ``cite``.
    """
    count = page_count(path)
    numbers = [page_number] if page_number else range(1, count + 1)
    pages = [render_page(path, i, RENDER_SCALE).convert("RGBA") for i in numbers]
    font = _font(12)
    out_pages = []
    for i, img in zip(numbers, pages):
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        mine = [(bbox, label, kind) for page, bbox, label, kind in boxes if page == i]
        pad = 3
        rects = [tuple(v * RENDER_SCALE + o for v, o in zip(b, (-pad, -pad, pad, pad))) for b, _, _ in mine]
        for rect, (_, _, kind) in zip(rects, mine):
            if kind == "cite":
                d.rectangle(rect, fill=CITE_FILL, outline=CITE_COLOUR + (220,), width=2)
            else:
                d.rectangle(rect, fill=FIELD_COLOUR + (38,), outline=FIELD_COLOUR + (255,), width=2)
        placed: list[tuple[float, float, float, float]] = []
        # outermost boxes first, so a badge stays next to its own box when neighbours compete
        order = sorted(zip(rects, mine), key=lambda rm: -rm[0][2] if (rm[0][0] + rm[0][2]) > img.width else rm[0][0])
        for rect, (_, label, kind) in order:
            if not label:
                continue
            colour = (CITE_COLOUR if kind == "cite" else FIELD_COLOUR) + (255,)
            bw, bh = d.textlength(label, font=font) + 10, 17
            cy = (rect[1] + rect[3]) / 2
            right = (rect[0] + rect[2]) / 2 > img.width / 2
            # badges sit beside the box, pushed sideways past other boxes and badges so they never cover text
            bx = rect[2] + 8 if right else rect[0] - bw - 8
            obstacles = [r for r in rects if r is not rect and r[1] < cy + bh / 2 and r[3] > cy - bh / 2] + placed
            moved, shifted = True, False
            while moved:
                moved = False
                for r in obstacles:
                    if bx < r[2] + 2 and bx + bw > r[0] - 2 and cy - bh / 2 < r[3] and cy + bh / 2 > r[1]:
                        bx = r[2] + 4 if right else r[0] - bw - 4
                        moved = shifted = True
            bx = min(max(bx, 2), img.width - bw - 2)
            anchor = rect[2] if right else rect[0]
            end = bx + bw / 2
            if shifted:  # route the leader along the box bottom so it does not cross a neighbour's text
                y = rect[3] + 2
                d.line((rect[0] if not right else (rect[0] + rect[2]) / 2, y, end, y), fill=colour, width=1)
                d.line((end, y, end, cy + bh / 2), fill=colour, width=1)
            else:
                d.line((anchor, cy, bx if right else bx + bw, cy), fill=colour, width=1)
            d.rounded_rectangle((bx, cy - bh / 2, bx + bw, cy + bh / 2), radius=4, fill=colour)
            d.text((bx + 5, cy - bh / 2 + 1), label, font=font, fill=(255, 255, 255, 255))
            placed.append((bx, cy - bh / 2, bx + bw, cy + bh / 2))
        out_pages.append(Image.alpha_composite(img, overlay).convert("RGB"))
    width = max(p.width for p in out_pages)
    height = sum(p.height for p in out_pages) + PAGE_GAP * (len(out_pages) - 1)
    sheet = Image.new("RGB", (width, height), (232, 226, 214))
    y = 0
    for p in out_pages:
        sheet.paste(p, (0, y))
        y += p.height + PAGE_GAP
    return sheet


def page_count(path) -> int:
    try:
        with pdfium.PdfDocument(str(path)) as pdf:
            count = len(pdf)
    except pdfium.PdfiumError as exc:
        raise PDFInputError(f"{Path(path).name}: unable to render PDF ({exc})") from exc
    if not count:
        raise EmptyPDFError(f"{Path(path).name}: zero-page PDF")
    return count


def evidence(result):
    for name, fv in result.fields.items():
        yield name, fv
        for i, row in enumerate(fv.rows or [], 1):
            for key, cell in row.items():
                yield f"{name}[{i}].{key}", cell


def field_rows(result: ExtractionResult) -> list[list]:
    rows = []
    for i, (name, cell) in enumerate(evidence(result), 1):
        value = f"{len(cell.rows)} rows" if getattr(cell, "rows", None) is not None else cell.value
        rows.append([i, name, value, cell.status, cell.source.page if cell.source else None,
                     cell.source.text if cell.source else ""])
    return rows


def field_boxes(result: ExtractionResult | None) -> list:
    return [(cell.source.page, cell.source.bbox, str(i), "field")
            for i, (_, cell) in enumerate(evidence(result), 1) if cell.source] if result else []


def evidence_html(result):
    cells = {}
    fields = []
    for i, name, value, status, page, text in field_rows(result):
        value = "—" if value is None else escape(str(value))
        badge = f"<span class='badge {status}'>{status}</span>"
        source = f"#{i} · p. {page} · {escape(text)}" if page else "—"
        if name in result.fields:
            fields.append(f"<tr><th>{escape(name)}</th><td>{value}</td><td>{badge}</td><td>{source}</td></tr>")
        else:
            cells[name] = f"{value}<br>{badge}<br><small>{source}</small>"
    tables = ["<table><thead><tr><th>Field</th><th>Value</th><th>Status</th><th>Source box</th></tr></thead><tbody>"
              + "".join(fields) + "</tbody></table>"]
    for name, field in result.fields.items():
        if not field.rows:
            continue
        keys = list(dict.fromkeys(k for row in field.rows for k in row))
        head = "".join(f"<th>{escape(k)}</th>" for k in keys)
        rows = []
        for i in range(1, len(field.rows) + 1):
            data = "".join(f"<td>{cells.get(f'{name}[{i}].{k}', '—')}</td>" for k in keys)
            rows.append(f"<tr><th>{i}</th>{data}</tr>")
        tables.append(f"<h3>{escape(name.replace('_', ' ').capitalize())}</h3><table><thead><tr><th>Row</th>{head}</tr></thead><tbody>"
                      + "".join(rows) + "</tbody></table>")
    return "<div class='evidence'>" + "".join(tables) + "</div>"


def cite_boxes(answer: Answer | None) -> list:
    if answer is None:
        return []
    return [(c.page, c.bbox, f"[{c.n}]", "cite") for c in answer.citations]


def answer_markdown(answer: Answer) -> str:
    lines = [f"**{escape(answer.answer)}**", ""]
    for c in answer.citations:
        snippet = " ".join(c.text.split())
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        lines.append(f"[{c.n}] page {c.page}: {escape(snippet)}")
        lines.append("")
    lines.append(f"<span class='ms-muted'>Retriever: {answer.retriever} · Model: {answer.model}</span>")
    return "\n".join(lines)


CSS = """
:root, .gradio-container { --ms-ink:#1c1a17; --ms-rust:#8a3a24; --ms-paper:#f3efe6; --ms-cream:#faf7f0; }
.gradio-container { background: var(--ms-cream) !important; font-family: Georgia, 'Times New Roman', serif !important; max-width: 1240px !important; }
.ms-header { border-bottom: 1px solid var(--ms-ink); padding: 10px 4px 12px; margin-bottom: 4px; }
.ms-brand { letter-spacing: .22em; font-size: 12px; color: var(--ms-rust); font-weight: 700; }
.ms-header h1 { font-family: Georgia, serif; font-weight: 400; font-size: 30px; margin: 2px 0 2px; color: var(--ms-ink); }
.ms-header p { margin: 0; color: #4a463f; font-style: italic; }
.ms-meta { margin-top: 8px; font-family: ui-monospace, Menlo, monospace; font-size: 12px; color: #6b665e; }
.ms-muted { color: #6b665e; font-size: 12px; }
.ms-banner { background:#f5e5cd; color:#53351d; padding:12px 16px; border-left:4px solid #8a3a24 }
.evidence { overflow:auto; max-height:30rem }
.evidence table { border-collapse:collapse; width:100%; font:13px system-ui }
.evidence th,.evidence td { text-align:left; padding:6px; border-bottom:1px solid #ddd5c6 }
.badge { border-radius:12px; background:#edeae5; padding:2px 7px }
.verified { background:#d9efdf; color:#245d38 }.ambiguous { background:#fff0c5; color:#6a4a04 }
.ungrounded { background:#fae0d8; color:#8a3a24 }
footer { display: none !important; }
"""


class DemoResults:
    """Read and write through the same cache for UI and cache-only requests."""

    def __init__(self, settings: Settings, readonly: bool):
        self.settings = settings
        self.readonly = readonly
        self.cache = ResultCache(settings.cache_dir)

    def lookup(self, path, kind, key, compute):
        cached = self.cache.get(path, kind, key, self.settings, allow_legacy=False)
        if cached is not None:
            return cached, "Precomputed"
        if self.readonly:
            cached = self.cache.get(path, kind, key, self.settings)
            if cached is not None:
                return cached, "Precomputed (legacy cache)"
            raise LookupError("No precomputed result for this document and selection.")
        record = compute()
        self.cache.put(path, kind, key, self.settings, record)
        return record, "Computed"

    def extract(self, path, schema_name, order, comma):
        schema = load_schema(schema_name)
        effective = with_locale(schema, None if order == "Schema default" else order,
                                None if comma == "Schema default" else comma == "Comma")
        key = schema_name
        if (effective.date_order, effective.decimal_comma) != (schema.date_order, schema.decimal_comma):
            key = f"{key}|{effective.date_order}|decimal_comma={effective.decimal_comma}"
        data, note = self.lookup(path, "extract", key,
                                 lambda: run_extract(path, effective, self.settings).to_json_dict())
        return ExtractionResult.model_validate(data), note

    def ask(self, path, question):
        data, _ = self.lookup(path, "ask", question, lambda: run_ask(path, question, self.settings).model_dump())
        answer = Answer.model_validate(data)
        passages = {c.n: c for c in answer.citations}
        cited = cited_numbers(answer.answer, set(passages))
        if not cited or answer.answer.lower().startswith("not found"):
            return answer.model_copy(update={"answer": "Not found in the document.", "citations": []})
        return answer.model_copy(update={"citations": [passages[n] for n in cited]})


def build_app(settings: Settings | None = None):
    import gradio as gr

    settings = settings or Settings.from_env()
    readonly = os.environ.get("MS_DEMO_PRECOMPUTED") == "1"
    service = DemoResults(settings, readonly)
    samples, schemas = list_samples(), schema_names()
    initial = "Choose a sample." if readonly else "Choose a sample or upload a PDF."

    def preview(path):
        count, image, status, name = 0, None, initial, gr.skip()
        if path:
            try:
                count = page_count(path)
                image = draw_document(path, [], 1)
                name = guess_schema(path)
                name = name if name in schemas else schemas[0]
                status = f"Loaded {Path(path).name}."
            except (PDFInputError, OSError) as exc:
                status = str(exc)
        return (path if count else None, image, gr.update(choices=list(range(1, count + 1)), value=1 if count else None),
                name, "", status, None, "", "", "", None)

    def view(path, number, record, citations):
        if not path or not number:
            return None
        r = ExtractionResult.model_validate(record) if record else None
        a = Answer.model_validate(citations) if citations else None
        return draw_document(path, field_boxes(r) + cite_boxes(a), int(number))

    def do_extract(path, schema_name, order, comma, number):
        if not path:
            return "", None, initial, None, "", "", "", None
        try:
            r, note = service.extract(path, schema_name, order, comma)
        except (LookupError, NoTextLayerError, PDFInputError) as exc:
            return "", view(path, number, None, None), str(exc), None, "", "", "", None
        data = r.to_json_dict()
        # A browser-local download also works when the result cache is read-only.
        payload = base64.b64encode(json.dumps(data, indent=2, ensure_ascii=False).encode()).decode()
        download = f'<a download="extraction.json" href="data:application/json;base64,{payload}">Download JSON</a>'
        diagnostics = json.dumps(data["diagnostics"], ensure_ascii=False, indent=2)
        issues = "".join(f"<li>{escape(', '.join(i.fields))} · {escape(i.message)}</li>" for i in r.issues)
        detail = (f"<b>Validation issues ({len(r.issues)})</b><ul>{issues}</ul>"
                  f"<details><summary>Extraction diagnostics</summary><pre>{escape(diagnostics)}</pre></details>")
        return (evidence_html(r), view(path, number, data, None), f"{note} · {r.backend} / {r.model}",
                data, detail, download, "", None)

    def do_ask(path, question, record, number):
        if not path or not question.strip():
            return "Choose a document and enter a question.", view(path, number, record, None), None
        try:
            a = service.ask(path, question.strip())
        except (LookupError, NoTextLayerError, PDFInputError) as exc:
            return str(exc), view(path, number, record, None), None
        return answer_markdown(a), view(path, number, record, a.model_dump()), a.model_dump()

    with gr.Blocks(title="Document extractor · Modelshifts", analytics_enabled=False) as demo:
        gr.HTML("<header class='ms-header'><div class='ms-brand'>MODELSHIFTS</div>"
                "<h1>Document extractor</h1><p>Inspect extracted fields and their printed sources.</p>"
                f"<div class='ms-meta'>{escape(settings.backend)} / {escape(settings.model_name)} · "
                f"v{__version__}</div></header>")
        if readonly:
            gr.HTML("<aside class='ms-banner'><b>PRECOMPUTED</b> · Read-only sample results. Model loading is disabled.</aside>")
        current, result_state, citation_state = gr.State(None), gr.State(None), gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=340):
                with gr.Row():
                    sample = gr.Dropdown(samples, value=None, label="Sample PDF", interactive=True)
                    upload = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath", visible=not readonly)
                with gr.Row():
                    schema = gr.Dropdown(schemas, value="invoice" if "invoice" in schemas else schemas[0],
                                         label="Schema", interactive=True)
                    order = gr.Dropdown(["Schema default", "DMY", "MDY"], value="Schema default", label="Date order")
                    comma = gr.Dropdown(["Schema default", "Comma", "Point"], value="Schema default", label="Decimal mark")
                extract_btn = gr.Button("Load fields" if readonly else "Extract fields", variant="primary")
                status = gr.Markdown(initial)
                table, diagnostics, download = gr.HTML(), gr.HTML(), gr.HTML()
                question = gr.Textbox(label="Ask the document", placeholder="When is payment due?")
                ask_btn = gr.Button("Load answer" if readonly else "Ask")
                answer = gr.Markdown()
            with gr.Column(scale=6, min_width=360):
                number = gr.Dropdown([], value=None, label="Page", interactive=True)
                page = gr.Image(type="pil", label="Field and citation boxes", height=720, interactive=False)
        outputs = [current, page, number, schema, table, status, result_state, diagnostics, download, answer, citation_state]
        sample.input(lambda name: (*preview(str(samples_dir() / name) if name in samples else None), None),
                     sample, [*outputs, upload])
        if not readonly:
            upload.upload(lambda path: (*preview(path), None), upload, [*outputs, sample])
        extract_btn.click(do_extract, [current, schema, order, comma, number],
                          [table, page, status, result_state, diagnostics, download, answer, citation_state])
        for event in (ask_btn.click, question.submit):
            event(do_ask, [current, question, result_state, number], [answer, page, citation_state])
        number.input(view, [current, number, result_state, citation_state], page)
    return demo


def theme():
    import gradio as gr

    return gr.themes.Base(
        primary_hue=gr.themes.colors.orange,
        neutral_hue=gr.themes.colors.stone,
        font=[gr.themes.Font("Georgia"), gr.themes.Font("Times New Roman"), gr.themes.Font("serif")],
        font_mono=[gr.themes.Font("ui-monospace"), gr.themes.Font("Menlo"), gr.themes.Font("monospace")],
        radius_size=gr.themes.sizes.radius_md,
    )


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    demo = build_app()
    demo.queue().launch(server_name=host, server_port=port, share=share, theme=theme(), css=CSS)
