**document-extractor** converts PDF invoices and contracts into schema-defined JSON using a local Hugging Face model or an OpenAI-compatible endpoint. It links extracted fields and invoice cells to printed words, flags ambiguous matches and validation issues, and answers questions with cited passages. The ModelShifts showcase includes deterministic synthetic PDFs, a Gradio evidence viewer, and a generator for offline reports from saved evaluations.

<p align="center"><img src="assets/banner.svg" alt="document-extractor" width="100%"></p>
<p align="center">
  <img alt="Status · Round 2" src="https://img.shields.io/badge/status-round%202-8a3a24?style=flat-square">
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-1c1a17?style=flat-square">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-1c1a17?style=flat-square">
</p>

## Features

- Extract typed scalar fields and invoice rows. Each field or cell records the model's spelling, its typed value, grounding status and any source box.
- Check invoice arithmetic, row extensions, date order and currency codes. Failed checks appear in the result alongside the original values.
- Retrieve passages from a single document and ask for a cited answer. Missing or invalid citation numbers trigger abstention.
- Process a folder as CSV, JSON or JSON Lines with an outcome per input.
- Inspect page images, cell evidence, diagnostics and JSON downloads in Gradio. A read-only mode serves precomputed results on CPU.
- Open a generated HTML evaluation report directly in a browser, including its images and overlays, offline.

<p align="center">
  <img src="assets/demo.gif" alt="v1 web demo recording: a synthetic invoice is selected, extracted fields appear with source boxes, and a question is answered with a cited passage" width="100%">
</p>
<p align="center"><sub>Recording of the earlier v1 interface (<a href="assets/demo.mp4">MP4</a>), computed with Qwen2.5-1.5B-Instruct on CPU. The current demo adds status badges, line items, diagnostics and JSON download; it has not been re-recorded.</sub></p>

## Architecture

```mermaid
flowchart LR
  PDF[PDF] --> Words[Page words and boxes]
  PDF --> OCR[OCR for image pages] --> Words
  Words --> Windows[Page and line windows]
  Schema[YAML schema and locale] --> Extract[Extract JSON with bounded retry]
  Windows --> Extract
  Extract --> Scalars[Ground scalar fields]
  Extract --> Rows[Anchor line items and ground cells]
  Scalars --> Merge[Merge evidence across windows]
  Rows --> Merge
  Merge --> Validate[Arithmetic, dates and currency]
  Validate --> Result[Extraction JSON]
  Words --> Retrieve[Retrieve passages]
  Retrieve --> Answer[Cited answer or abstention]
  Result --> Eval[Evaluate against truth]
  Answer --> Eval
  Eval --> Report[Offline HTML report]
```

## Two interchangeable backends

Pick one with `MS_BACKEND` in `.env`. The rest of the pipeline does not change.

| | (a) Bring your own API key | (b) Open-source on Hugging Face |
|---|---|---|
| **What** | Any OpenAI-compatible endpoint | Open models, run locally with `transformers` |
| **Set** | `MS_BACKEND=api`, `MS_API_BASE`, `MS_API_KEY`, `MS_MODEL` | `MS_BACKEND=hf`, optionally `MS_HF_MODEL` |
| **Scanned pages** | `MS_VISION_MODEL` (a vision model on the same endpoint) | Florence-2 |
| **Q&A retrieval** | `MS_EMBED_MODEL` if set, otherwise BM25 | bge-m3 |
| **Good for** | Fastest start, strongest hosted models | Data stays on your machines, no per-call cost |

**Default open-source models**

| Model | Used for | License |
|---|---|---|
| [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | field extraction and answers | Apache-2.0 |
| [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) | embeddings for retrieval | MIT |
| [`florence-community/Florence-2-large`](https://huggingface.co/florence-community/Florence-2-large) | OCR for scanned pages (`transformers`-native copy of [`microsoft/Florence-2-large`](https://huggingface.co/microsoft/Florence-2-large)) | MIT |

On a machine without a GPU, set `MS_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct`. The 7B model needs a GPU or a lot of memory.
`MS_RETRIEVER=bm25` skips the bge-m3 download and uses keyword retrieval instead.

## Quickstart

Use Python 3.11 or later. For the API backend and interactive demo, install the following extras from the checkout.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[api,demo]'
cp .env.example .env
```

Set `MS_BACKEND=api`, `MS_API_BASE` (the endpoint's v1 URL), and `MS_MODEL`. Set `MS_API_KEY` when the endpoint requires it. `MS_VISION_MODEL` enables scan OCR on the same endpoint. With the default retriever setting, Q&A uses BM25 unless `MS_EMBED_MODEL` is configured.

For local inference, install `.[hf,demo]` and set `MS_BACKEND=hf`. The defaults are Qwen2.5-7B-Instruct for generation, bge-m3 for embeddings, and Florence-2-large for OCR. Models download on first use. Set `MS_RETRIEVER=bm25` for keyword retrieval. The precomputed demo needs only `.[demo]` and a populated result cache. [Configuration](.env.example) · [CPU Space setup](docs/huggingface-space.md)

### Using the API backend and a local OpenAI-compatible server

Any OpenAI-compatible endpoint works. In `.env`:

```bash
MS_BACKEND=api
MS_API_BASE=https://your-provider.example/v1
MS_API_KEY=your-api-key
MS_MODEL=your-chat-model
```

To try it without a paid key, run an open model behind a local OpenAI-compatible server, for example [llama-cpp-python](https://github.com/abetlen/llama-cpp-python):

```bash
pip install "llama-cpp-python[server]" huggingface_hub \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu   # prebuilt CPU wheels, no compiler needed
hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models
python -m llama_cpp.server --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf --n_ctx 8192 --port 8001
# then: MS_API_BASE=http://127.0.0.1:8001/v1  MS_API_KEY=local  MS_MODEL=qwen2.5-1.5b-instruct-q4_k_m
```

## CLI and demo

```bash
document-extractor extract samples/invoice-us.pdf --schema invoice --date-order MDY --out invoice.json
document-extractor extract samples/invoice-german.pdf --schema schemas/invoice.yaml --decimal-comma
document-extractor ask samples/contract-supply.pdf "Which laws govern this agreement?" --json
document-extractor batch samples --glob 'invoice-*.pdf' --schema invoice --out invoices.csv
document-extractor batch samples --schema invoice --out outcomes.jsonl --jsonl
document-extractor serve --host 127.0.0.1 --port 7860
```

`extract` writes one result to stdout or `--out`. Both `extract` and `batch` accept `--date-order DMY|MDY` and `--decimal-comma` / `--no-decimal-comma`. Unspecified options retain the schema settings. `ask` prints an answer with page references or the complete answer object with `--json`.

Batch JSON is an array. Successes retain the extraction keys at the top level. Every input has `file`, `outcome`, `error` and `duration_seconds`. Outcomes are `ok`, `error` and `skipped-no-OCR`. JSON Lines uses one such object per line. CSV includes value, page and status columns, JSON-encoded row values and cell evidence, checks, issues and diagnostics. Single-document commands return exit code 2 for unreadable, encrypted or zero-page PDFs. Batch continues after individual errors.

`python app.py` also launches the demo. Choose a sample or upload a PDF, select its schema and locale, then extract. Numbered source boxes correspond to field and cell entries on the selected page. The demo discovers schema files in `schemas/*.yaml`. Set `MS_DEMO_PRECOMPUTED=1` to browse cached sample extractions and answers. Cache misses display a message. The original interface is shown in the [archived demo recording](assets/demo.mp4).

## Schemas and output

The bundled invoice schema defines invoice number, dates, seller, buyer, currency, subtotal, tax, total and line items. The contract schema defines title, parties, effective date, term, notice period, payment terms and governing law. YAML supports `string`, `date`, `number`, `integer` and an `array` with a mapping of scalar `items`. Dates serialize as ISO calendar dates. Numbers serialize as JSON numbers. The `raw` field preserves the original spelling. [Invoice](schemas/invoice.yaml) · [Contract](schemas/contract.yaml)

A field carries `value`, `raw`, `provided`, `source`, `status`, `match_score` and `candidates`. Arrays add `rows` with the same evidence for each cell. Source coordinates use PDF points from the top left and one-based page numbers. Document-level `diagnostics`, `checks` and `issues` accompany `fields`. [Extraction JSON Schema](docs/output-schema.json) · [Design and status definitions](docs/design.md)

## Results

Measured results — see eval/*.md

From an installed checkout with a configured backend, run the evaluator, then build the offline report. Replace `<name>` with your run name.

```bash
python scripts/evaluate.py --qa --out 'eval/<name>.json'
python scripts/build_report.py
```

Open `report/index.html` locally. The builder reads `eval/*.json` by default. To select one run, pass the JSON path as a positional argument. Both scripts accept `--samples` for a different corpus. Building the report requires the core PDF dependencies. Viewing it needs only a browser.

Evaluation `--out` writes a JSON **object** and a sibling Markdown report. Consumers can read each extraction at `attempts[].result`.

| JSON key | Contents |
|---|---|
| `metadata` | UTC run start, backend, model, Git SHA, host CPU count, window and output budgets, optional operator-reported server thread count |
| `attempts[]` | File, duration, error, result or null, locale run, and metrics. Readable annotations and schema settings are recorded alongside them. |
| `metrics` | Default-locale aggregate, including `scalars`, `line_item_cells`, `per_field`, row F1 and validation flags. `total` retains the combined denominator for earlier consumers. |
| `metrics_by_locale` | Default results and, when options differ, a hinted aggregate over the same corpus. Documents with unchanged settings reuse the default attempt. |
| `qa[]`, `qa_totals` | Saved answers, passages, errors, durations, and answer, first-page and joint correctness |

The evaluator scores value correctness, explicit null abstention, bbox annotation coverage, and joint value and location on annotated targets. Location requires the correct page and box IoU of at least 0.5. Row F1 consumes each matching prediction once. Failed extractions contribute misses when the truth and schema can be read. Unreadable annotations generate an error record. `--window-chars` overrides the document-text budget for a run. `MS_EVAL_SERVER_THREADS` records the inference server's thread setting when supplied by its operator.

## Known failure modes / limitations

- Line items use a hard-coded four-column invoice layout in description, quantity, unit price, amount order. Reordered columns, wrapped descriptions and rows split across windows can lose cell evidence.
- Window budgets count document characters. Prompt instructions, model tokenization and output also consume context. Very long individual words may be clipped. A length-limited extraction gets one larger retry, which may still exceed the backend's context.
- Only part of the synthetic truth has drawn boxes. Bbox coverage is the annotated fraction of non-null targets. A value can be correct while its location is wrong or unavailable.
- Ambiguous numeric dates depend on an explicit order. The schema defaults to DMY and decimal comma off. Hints in fixture truth are evaluated separately. Number formatting and OCR errors can affect both parsing and grounding.
- Small models can omit keys, repeat rows, contradict the document or cite an unrelated passage. Text matching verifies printed evidence, not the semantic choice of field. Q&A scoring uses accepted and rejected phrases and a cited page.
- The corpus is synthetic. API vision OCR quality depends on the selected endpoint. Dense scans can produce approximate word boxes. The numeric `value` uses binary floating point and can lose precision for large amounts. The `raw` spelling retains the printed digits returned by the model.

## Tests and roadmap

```bash
pip install -e '.[dev,demo]'
python scripts/make_samples.py
pytest -q
```

Tests use mocked model replies and local synthetic PDFs. Future work includes reranking retrieved passages, evaluating API vision OCR on real scans, and hosting a public demo.

## License

MIT © Modelshifts Technology Pte. Ltd. [License](LICENSE)
