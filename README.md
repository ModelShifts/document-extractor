<p align="center">
  <img src="assets/banner.svg" alt="document-extractor by Modelshifts" width="100%">
</p>

<p align="center"><strong>A PDF goes in. Structured fields and line-item tables come out, each one pointing back to the printed words on the page.</strong></p>

<p align="center">
  <a href="https://github.com/ModelShifts/document-extractor/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/ModelShifts/document-extractor/ci.yml?branch=main&label=CI&style=flat-square&color=8a3a24"></a>
  <img alt="Status: v2" src="https://img.shields.io/badge/status-v2-8a3a24?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-1c1a17?style=flat-square">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-1c1a17?style=flat-square">
</p>

<p align="center">
  <img src="assets/demo.gif" alt="Web demo on an invoice: extracted fields appear with numbered source boxes on the page, and a question is answered with a cited passage." width="100%">
</p>
<p align="center"><sub>Web demo recording (<a href="assets/demo.mp4">MP4</a>), replaying results computed by Qwen2.5-1.5B-Instruct on CPU. v2 adds line-item cell evidence, grounding status badges, validation diagnostics, and JSON download in the live app.</sub></p>

## The problem

Imagine a finance operations desk that closes the week by retyping 400 invoices. Each one is a PDF: a number, a due date, line items, a total, two company names. Someone opens the file, finds those fields, and keys them into a spreadsheet. The work is careful and slow, and a transposed digit is easy to miss until a payment comes back.

The useful result is not a model that can “read PDFs.” It is a list of fields and table rows a person can audit, because every value still knows the place on the page it came from—and flags when the math or grounding does not line up.

## What v2 adds

- **Typed scalars and invoice line-item tables.** Every extracted field and table cell records the model's `raw` spelling, typed `value`, grounding `status`, `match_score`, candidate matches, and source bounding box.
- **Built-in arithmetic and consistency checks.** Verifies line-item extensions, subtotal/tax/total sums, date order, and currency codes; failed checks appear in `checks` and `issues` alongside the raw values.
- **Cited Q&A with abstention.** Retrieves passages from a single document and requires grounded citation numbers—missing or invalid citations trigger explicit abstention instead of guesswork.
- **Resilient batch runs.** Processes folders into CSV, JSON, or JSON Lines with per-file outcomes (`ok`, `error`, `skipped-no-OCR`) and durations.
- **Offline interactive HTML evaluation report.** `scripts/build_report.py` compiles saved evaluation runs into a self-contained `report/index.html` with rendered page overlays you can inspect locally in any browser.

## How it works

The pipeline is five steps, and a sixth if you ask a question.

1. A PDF or a scan comes in.
2. The page is read into words with coordinates. Scanned pages go through Florence-2 (or a configured vision model on the API backend).
3. A YAML schema lists the fields and array columns you want — invoice number, line items, totals, parties, dates. No extraction code to write.
4. Each returned value and cell is matched back to the printed words on the page, then checked for arithmetic, date order, and currency consistency.
5. You get JSON, and every value carries its page, bounding box, source text, and grounding status.

Ask a question (“When is payment due?”) and a retriever — `bge-m3`, or BM25 — picks passages; the model answers with citations or abstains when evidence is missing. Point it at a folder and it writes one CSV, JSON, or JSONL for the run.

<p align="center">
  <img src="assets/pipeline.svg" alt="Pipeline: a PDF or scan is read into words with page boxes; a YAML schema drives field extraction; each value is grounded back to the printed words, producing JSON with page, bounding box and source text. A parallel path answers questions from retrieved passages with citations. The same pipeline runs on an OpenAI-compatible API or on open models from Hugging Face." width="100%">
</p>
<p align="center"><sub>The same pipeline, whether the backend is your API or open models on your own machine.</sub></p>

One of the samples, before and after:

<p align="center">
  <img src="assets/before-after.png" alt="Left: tax invoice invoice-northwind-classic.pdf, from Northwind Parts Pte. Ltd. to Example Logistics Pte. Ltd., invoice NWP-2026-0412, total due SGD 5,496.68. Right: the nine extracted fields, all correct, each sourced to matching text on page 1." width="100%">
</p>
<p align="center"><sub><code>invoice-northwind-classic.pdf</code> beside the extract. All nine scalar fields correct, all nine sourced. <a href="scripts/evaluate.py"><code>scripts/evaluate.py</code></a>.</sub></p>

Think of each field as a claim, and the bounding box as the exhibit attached to it.

## Results

### v2 harder 12-PDF corpus (scalars + multi-page line items + locale formats)

The synthetic corpus in `samples/` now covers **12 PDFs** (including US MDY dates, German decimal-comma invoices, credit notes, noisy scans, multi-page invoices with line-item tables, and contracts) plus Q&A fixtures in [`samples/qa.json`](samples/qa.json).

On the local OpenAI-compatible API backend (`Qwen2.5-1.5B-Instruct`, Q4_K_M on CPU, without a vision OCR model):

- **Text-layer scalar fields:** **83 / 88 (94.3%)** correct
- **Line-item row F1:** **0.820** (up from 0.513 before multi-page truncation fixes)
- **Combined targets (scalars + line-item cells, incl. 2 un-OCR'd scans):** **248 / 338** (up from 154 / 338 in Round 1)
- **Two-page table invoice (`invoice-placeholder-two-page.pdf`):** **9 / 9 scalars** and **85 / 120 line-item cells**

Run the evaluator and build the offline HTML report yourself:

```bash
python scripts/evaluate.py --qa --out 'eval/<name>.json'
python scripts/build_report.py
```

Open `report/index.html` locally. The builder reads `eval/*.json` by default; pass a JSON path to select one run.

### v1 7-PDF baseline (scalars only, Hugging Face + Florence-2 OCR)

On the original 7-PDF scalar benchmark (four invoice layouts, two contracts, and one image-only scan), the Hugging Face backend with Qwen2.5-1.5B-Instruct + Florence-2 got **60 / 61 fields correct (98%)**, with **60 / 60** correct values carrying matching source boxes (9.0–22.1 s/doc). Raw table: [`docs/eval.md`](docs/eval.md).

## Why it matters

A total without a source is a rumour. A total with a bounding box and an arithmetic check is a claim you can audit — from `5,496.68` back to the printed “SGD 5,496.68” on the page, and reject it if the box or sum is wrong. That is the difference between an extract you retype to be safe, and an extract you can actually use.

It fits anywhere a team already files PDFs and maintains a spreadsheet: accounts payable, contract intake, a records desk. The schema is a YAML file, so the fields can change without changing the code. The backend can be a hosted API or open models on your own machine; the rest of the pipeline stays the same.

## Quickstart

Use Python 3.11 or later. For the API backend and interactive demo:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[api,demo]'
cp .env.example .env
```

Set `MS_BACKEND=api`, `MS_API_BASE` (the endpoint's v1 URL), and `MS_MODEL`. Set `MS_API_KEY` when the endpoint requires it. `MS_VISION_MODEL` enables scan OCR on the same endpoint. With the default retriever setting, Q&A uses BM25 unless `MS_EMBED_MODEL` is configured.

For local inference, install `.[hf,demo]` and set `MS_BACKEND=hf`. The defaults are Qwen2.5-7B-Instruct for generation, `bge-m3` for embeddings, and `Florence-2-large` for OCR. Models download on first use. Set `MS_RETRIEVER=bm25` for keyword retrieval. The precomputed demo needs only `.[demo]` and a populated result cache. [Configuration](.env.example) · [CPU Space setup](docs/huggingface-space.md)

## CLI and demo

```bash
# single PDF extraction with locale hints
document-extractor extract samples/invoice-us.pdf --schema invoice --date-order MDY --out invoice.json
document-extractor extract samples/invoice-german.pdf --schema schemas/invoice.yaml --decimal-comma

# cited Q&A (abstains if no valid citation is grounded)
document-extractor ask samples/contract-supply.pdf "Which laws govern this agreement?" --json

# batch folder to CSV, JSON, or JSON Lines
document-extractor batch samples --glob 'invoice-*.pdf' --schema invoice --out invoices.csv
document-extractor batch samples --schema invoice --out outcomes.jsonl --jsonl

# web demo at http://127.0.0.1:7860 (python app.py does the same)
document-extractor serve --host 127.0.0.1 --port 7860
```

`extract` writes one result to stdout or `--out`. Both `extract` and `batch` accept `--date-order DMY|MDY` and `--decimal-comma` / `--no-decimal-comma`. Batch JSON is an array with per-file `file`, `outcome` (`ok`, `error`, `skipped-no-OCR`), `error`, and `duration_seconds`. Single-document commands return exit code 2 for unreadable, encrypted, or zero-page PDFs; batch continues after individual errors.

`python app.py` also launches the Gradio demo. Choose a sample or upload a PDF, select its schema and locale, then extract. Set `MS_DEMO_PRECOMPUTED=1` to browse cached sample extractions and answers on CPU.

## Backends

<details>
<summary>Two interchangeable backends — API key or open models. The rest of the pipeline does not change.</summary>

Pick one with `MS_BACKEND` in `.env`.

| | (a) Bring your own API key | (b) Open-source on Hugging Face |
|---|---|---|
| **What** | Any OpenAI-compatible endpoint | Open models, run locally with `transformers` |
| **Set** | `MS_BACKEND=api`, `MS_API_BASE`, `MS_API_KEY`, `MS_MODEL` | `MS_BACKEND=hf`, optionally `MS_HF_MODEL` |
| **Scanned pages** | `MS_VISION_MODEL` (a vision model on the same endpoint) | Florence-2 |
| **Q&A retrieval** | `MS_EMBED_MODEL` if set, otherwise BM25 | bge-m3 |
| **Good for** | Fastest start, hosted models | Data stays on your machines, no per-call cost |

**Default open-source models**

| Model | Used for | License |
|---|---|---|
| [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | field extraction and answers | Apache-2.0 |
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | embeddings for retrieval | MIT |
| [`florence-community/Florence-2-large`](https://huggingface.co/florence-community/Florence-2-large) | OCR for scanned pages (`transformers`-native copy of [`microsoft/Florence-2-large`](https://huggingface.co/microsoft/Florence-2-large)) | MIT |

On a machine without a GPU, set `MS_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct`. `MS_RETRIEVER=bm25` skips the `bge-m3` download and uses keyword retrieval instead.

To try the API backend without a paid key, run an open model behind a local OpenAI-compatible server such as [llama-cpp-python](https://github.com/abetlen/llama-cpp-python):

```bash
pip install "llama-cpp-python[server]" huggingface_hub \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models
python -m llama_cpp.server --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf --n_ctx 8192 --port 8001
# then: MS_API_BASE=http://127.0.0.1:8001/v1  MS_API_KEY=local  MS_MODEL=qwen2.5-1.5b-instruct-q4_k_m
```

</details>

## Schemas and output

The bundled invoice schema defines invoice number, dates, seller, buyer, currency, subtotal, tax, total, and line items. The contract schema defines title, parties, effective date, term, notice period, payment terms, and governing law. YAML supports `string`, `date`, `number`, `integer`, and an `array` with a mapping of scalar `items`. [Invoice](schemas/invoice.yaml) · [Contract](schemas/contract.yaml)

A field carries `value`, `raw`, `provided`, `source`, `status`, `match_score`, and `candidates`. Arrays add `rows` with the same evidence for each cell. Source coordinates use PDF points from the top left and one-based page numbers. Document-level `diagnostics`, `checks`, and `issues` accompany `fields`. [Extraction JSON Schema](docs/output-schema.json) · [Design and status definitions](docs/design.md)

## Known limitations

- Line items use a four-column invoice layout (`description`, `quantity`, `unit_price`, `amount`). Reordered columns, heavily wrapped descriptions, or rows split across window boundaries can lose cell evidence.
- Ambiguous numeric dates depend on an explicit `--date-order` hint (`DMY` default; decimal comma off by default).
- Text matching verifies printed evidence on the page, not whether a small model picked the semantically right field.
- The bundled corpus is synthetic; API vision OCR quality depends on the configured vision endpoint.

## Tests and roadmap

```bash
pip install -e '.[dev,demo]'
python scripts/make_samples.py
pytest -q
```

Tests (127 passing) use mocked model replies and local synthetic PDFs—no model downloads required.

- [ ] Reranking retrieved passages with `BAAI/bge-reranker-v2-m3`
- [ ] Scanned-page OCR benchmarked with a real vision model on the API backend
- [ ] Hosted public demo

## License

[MIT](LICENSE) © Modelshifts Technology Pte. Ltd.

<p align="center"><sub>Part of the <a href="https://modelshifts.com/work">Modelshifts</a> showcase. December 2026, v2.</sub></p>
