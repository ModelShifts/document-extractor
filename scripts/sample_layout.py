"""Draw invoice values and record their locations in PDF points."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas


@dataclass
class InvoiceTruth:
    fields: dict = field(default_factory=dict)
    locations: dict = field(default_factory=dict)
    schema_options: dict = field(default_factory=dict)


def draw_value(c: Canvas, x: float, y: float, text: str, right: bool = False) -> dict:
    """Record the same font advance and baseline used to place the text."""
    font, size = c._fontname, c._fontsize
    width = pdfmetrics.stringWidth(text, font, size)
    if right:
        c.drawRightString(x, y, text)
        x -= width
    else:
        c.drawString(x, y, text)
    bottom = c._pagesize[1] - y - pdfmetrics.getDescent(font, size)
    return {"page": c.getPageNumber(), "bbox": [round(v, 3) for v in (x, bottom - size, x + width, bottom)]}


COLUMNS = ("description", "quantity", "unit_price", "amount")


def draw_row(c: Canvas, xs: tuple, y: float, cells: tuple, printed: tuple) -> tuple[dict, dict]:
    boxes = {}
    for i, (key, x, text) in enumerate(zip(COLUMNS, xs, printed)):
        boxes[key] = None if text is None else draw_value(c, x, y, text, right=i > 0)
    return dict(zip(COLUMNS, cells)), boxes


def _scan(source: bytes, path: Path, locations: dict) -> None:
    """Rasterise and rotate both the image and its annotation corners."""
    angle = 3.0
    w, h = A4
    with pdfium.PdfDocument(source) as pdf:
        image = pdf[0].render(scale=1.8).to_pil().convert("L")
    width, height = image.size
    image = image.rotate(angle, Image.Resampling.BICUBIC, fillcolor=255)
    noise = np.random.default_rng(1907).normal(0, 13, (height, width))
    pixels = np.asarray(image) * 0.77 + 33 + noise
    image = Image.fromarray(pixels.clip(0, 255).astype("uint8")).filter(ImageFilter.GaussianBlur(0.35))
    out = Canvas(str(path), pagesize=A4, invariant=1)
    out.drawImage(ImageReader(image), 0, 0, width=w, height=h)
    out.save()

    sin, cos = math.sin(math.radians(angle)), math.cos(math.radians(angle))

    def rotate(box: dict) -> None:
        left, top, right, bottom = box["bbox"]
        pts = []
        for x in (left, right):
            for y in (top, bottom):
                # PDFium rounds raster dimensions up; PIL rotates around the pixel centre.
                dx, dy = x * 1.8 - width / 2, y * 1.8 - height / 2
                pts.append(((width / 2 + cos * dx + sin * dy) * w / width,
                            (height / 2 - sin * dx + cos * dy) * h / height))
        xs, ys = zip(*pts)
        box["bbox"] = [round(v, 3) for v in (min(xs), min(ys), max(xs), max(ys))]

    for name, box in locations.items():
        if name == "line_items":
            for row in box:
                for cell in row.values():
                    rotate(cell)
        elif box:
            rotate(box)


def hard_invoice(path: Path, kind: str) -> InvoiceTruth:
    german, us, credit = kind == "german", kind == "us", kind == "credit"
    truth = InvoiceTruth()
    if german:
        truth.schema_options["decimal_comma"] = True
    if us:
        truth.schema_options["date_order"] = "MDY"
    buffer = io.BytesIO()
    c = Canvas(buffer, pagesize=A4, invariant=1)
    w, h = A4
    pages = [[("Calibration kit", 2, 617.28), ("Shipping sleeve", 4, 7.50)]]
    if german:
        pages = [[("Kalibriersatz", 2, 617.28), ("Versandhülse", 4, 7.50)]]
    if kind == "three-page":
        # The single kit is exactly the final total; the allowance offsets the other lines.
        pages = [[("Bulk transport kit", 1, 500), ("Packing sleeve", 2, 15)],
                 [("Storage tray", 4, 10), ("Assembly service", 3, 10)],
                 [("Volume allowance", 1, -100)]]
    if credit:
        pages = [[("Returned storage tray", 3, -40), ("Freight credit", 1, -15)]]
    sub = round(sum(q * unit for page in pages for _, q, unit in page), 2)
    tax = 0 if kind == "three-page" else round(sub * 0.10, 2)
    currency = "EUR" if german else ("USD" if us else "SGD")
    ids = {"three-page": "TAB-043", "german": "RE-028", "us": "US-039",
           "noisy": "SCAN-026", "credit": "CR-014"}

    def amount(value: float) -> str:
        text = f"{value:,.2f}"
        return text.translate(str.maketrans(".,", ",.")) if german else text

    def entry(key: str, label: str, value, printed: str, y: float) -> None:
        c.drawString(48, y, label)
        truth.fields[key] = value
        truth.locations[key] = draw_value(c, 245, y, printed)

    rows, boxes = [], []
    for n, items in enumerate(pages, 1):
        c.setFont("Helvetica-Bold", 19)
        title = "RECHNUNG" if german else ("CREDIT NOTE" if credit else "INVOICE")
        c.drawString(48, h - 65, title)
        c.setFont("Helvetica", 10)
        c.drawRightString(w - 48, h - 65, f"{n} / {len(pages)}")
        y = h - 106
        if n == 1:
            fmt = "%d.%m.%Y" if german else ("%m/%d/%Y" if us else "%d/%m/%Y")
            issue, due = date(2026, 3, 4), date(2026, 4, 8)
            seller = "Example Crate GmbH" if german else "Placeholder Crate Co."
            entry("invoice_number", "Belegnummer" if german else "Document number", ids[kind], ids[kind], y)
            entry("seller_name", "Lieferant" if german else "Seller", seller, seller, y - 18)
            entry("buyer_name", "Kunde" if german else "Buyer", "Sample Depot Ltd.", "Sample Depot Ltd.", y - 36)
            date_label = "Issued (MM/DD/YYYY)" if us else ("Rechnungsdatum" if german else "Issued")
            entry("invoice_date", date_label, issue.isoformat(), issue.strftime(fmt), y - 54)
            if credit:
                truth.fields["due_date"] = truth.locations["due_date"] = None
            else:
                entry("due_date", "Zahlbar bis" if german else "Due date", due.isoformat(), due.strftime(fmt), y - 72)
            entry("currency", "Währung" if german else "Currency", currency, currency, y - 90)
            y -= 138
        xs = (48, 340, 435, w - 48)
        c.setFont("Helvetica-Bold", 10)
        headers = ("Artikel", "Menge", "Einzelpreis", "Betrag") if german else ("Description", "Qty", "Unit price", "Amount")
        for i, label in enumerate(headers):
            (c.drawRightString if i else c.drawString)(xs[i], y, label)
        c.setFont("Helvetica", 10)
        for desc, qty, unit in items:
            y -= 20
            val = round(qty * unit, 2)
            row, loc = draw_row(c, xs, y, (desc, qty, unit, val), (desc, str(qty), amount(unit), amount(val)))
            rows.append(row)
            boxes.append(loc)
        if n == len(pages):
            y -= 48
            for key, label, value in (("subtotal", "Nettobetrag" if german else "Subtotal", sub),
                                      ("tax", "Umsatzsteuer" if german else "Tax", tax),
                                      ("total", "Gesamtbetrag" if german else "Total due", round(sub + tax, 2))):
                c.drawString(330, y, label)
                truth.fields[key] = value
                truth.locations[key] = draw_value(c, xs[-1], y, amount(value), right=True)
                y -= 18
        c.showPage()
    c.save()
    truth.fields["line_items"], truth.locations["line_items"] = rows, boxes
    if kind == "noisy":
        _scan(buffer.getvalue(), path, truth.locations)
    else:
        path.write_bytes(buffer.getvalue())
    return truth
