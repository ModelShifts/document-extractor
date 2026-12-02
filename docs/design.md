# Extraction and evidence

PDF words keep their one-based page number and a box in PDF points, in the order left, top, right, bottom. Image pages with little usable text take the OCR path. API vision boxes are mapped from the model's coordinate grid. OCR lines share their width among individual words, so their boxes are approximate.

## Grounding

| Status | Interpretation for a scalar |
|---|---|
| `verified` | A single best qualifying span supplies the page, printed text and bounding box. |
| `ambiguous` | Equally ranked spans or conflicting window values leave the source unresolved. |
| `ungrounded` | A supplied value failed type conversion or lacks qualifying evidence. |
| `missing` | The response supplied no usable value. Inspect `provided` and `raw` to distinguish omission, JSON null and a missing-value string. |

The matcher tries the raw spelling and variants of the typed value. Exact matches take precedence over fuzzy matches. Amounts must also agree numerically, including their sign. Same-line label words rank repeated values. Containing and contained matches of the same occurrence count once. `match_score` is text similarity and `candidates` counts best matches. Neither measures the probability that the model selected the correct business field.

Line-item descriptions anchor cells to a visual line. Four separated column groups localize description, quantity, unit price and amount. Otherwise cells are searched on the anchored line. Other cells can disambiguate a repeated description. An array takes the least-supported cell status, with ungrounded then ambiguous then missing taking precedence. An empty array has missing status. Its `value` holds plain rows and its `rows` holds cell evidence.

## Windows and repair

`MS_WINDOW_CHARS` bounds the text excerpt. Whole pages are packed together, then oversized pages split by line and word. An indivisible oversized word is clipped and sets `diagnostics.truncated`. The extraction prompt includes field descriptions, expected row keys and the effective numeric locale.

A chat endpoint gets a JSON-mode request until it explicitly rejects the format. The client remembers that rejection. A malformed object, an object without a requested key, or a scalar/array shape mismatch triggers one repair prompt. A reported generation length limit triggers a retry of the window at twice the initial `MS_MAX_NEW_TOKENS` budget. Both paths share the same retry allowance. Exhaustion records `parse_error` and the affected page numbers in `failed_windows`. Other successful windows still contribute evidence. `output_length` records a token-limit event and `repaired` records recovery.

Scalar merging prefers a locally verified candidate, then match quality and label context. The selected value is checked for document-wide ambiguity. Distinct non-null window proposals appear in `window_conflicts`. Repeated row proposals at the same cell coordinates collapse. Rows with distinct printed evidence survive.

## Validation

Checks run on the merged values. Invoice totals compare subtotal plus tax with total. Row extensions compare quantity times unit price with amount. The line sum compares row amounts with subtotal. These checks use Decimal arithmetic with a one-cent tolerance and reuse the supplied spelling where it represents the typed amount. Due date must be on or after invoice date. Currency uses a case-insensitive lookup against the bundled ISO 4217 code list. Missing operands yield a skipped check. Every failed check also appears in `issues`, with its rule, affected fields and explanation.

## Evaluation and provenance

Scalar and cell correctness have separate denominators. Bbox coverage counts annotated non-null targets. Joint value and location requires a correct value, matching page and IoU of at least 0.5. Null credit requires an explicit JSON null from a complete extraction. Greedy row assignment prioritizes cell agreement, then location agreement, consuming each prediction once. Q&A uses fixture phrases, contradictions and the first cited page. Expected abstentions require the canonical abstention and empty citations for joint credit.

The offline report reads saved attempts, uses embedded truth or matching sidecars, and renders the original PDF pages. It displays recorded errors even when an extraction or its PDF is unavailable. Older run files can lack a timestamp. The banner identifies missing metadata explicitly. A legacy list export can be rescored against available sidecars for its saved fields only. Such lists lack records for failed documents. Old result-cache entries can be opened in read-only mode. A historical scalar with a source is displayed as verified under its saved matcher, and missing provenance is left unknown.
