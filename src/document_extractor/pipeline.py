"""High-level helpers used by the CLI and the web demo."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from .config import Settings
from .extract import extract
from .llm import get_llm, get_ocr
from .models import Answer, Document, ExtractionResult
from .pdf import NoTextLayerError, load_pdf
from .qa import ask
from .retrieval import get_retriever
from .schema import Schema, load_schema, resolve_schema_path

_DOCS: dict[tuple, Document] = {}


def file_digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_document(path: str | Path, settings: Settings) -> Document:
    """Load a PDF, running OCR only when a page has no text layer. Results are memoised per file."""
    key = (str(path), file_digest(path), settings.backend, settings.api_base, settings.vision_model, settings.hf_ocr_model)
    if key in _DOCS:
        return _DOCS[key]
    try:
        doc = load_pdf(path)
    except NoTextLayerError:
        ocr = get_ocr(settings)
        if ocr is None:
            raise
        doc = load_pdf(path, ocr=ocr)
    _DOCS[key] = doc
    return doc


def run_extract(path: str | Path, schema: str | Path | Schema, settings: Settings) -> ExtractionResult:
    doc = load_document(path, settings)
    schema = schema if isinstance(schema, Schema) else load_schema(schema)
    return extract(doc, schema, get_llm(settings), backend=settings.backend,
                   window_chars=settings.window_chars)


def run_ask(path: str | Path, question: str, settings: Settings) -> Answer:
    doc = load_document(path, settings)
    return ask(doc, question, get_llm(settings), get_retriever(settings), backend=settings.backend)


class ResultCache:
    """Small JSON cache keyed by file content, task and model. Used by the web demo."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, path: str | Path, kind: str, key: str, settings: Settings, legacy: bool = False) -> Path:
        identity = f"{kind}|{key}|{settings.backend}|{settings.model_name}"
        if not legacy:
            schema_digest = ""
            if kind == "extract":
                try:
                    schema_digest = file_digest(resolve_schema_path(key.split("|")[0]))
                except FileNotFoundError:
                    pass
            identity = json.dumps(["v2", identity, schema_digest, settings.window_chars, settings.max_new_tokens,
                                   settings.retriever, settings.embed_model, settings.hf_embed_model,
                                   settings.vision_model, settings.hf_ocr_model])
        tag = hashlib.sha256(identity.encode()).hexdigest()[:16]
        return self.root / f"{file_digest(path)}-{kind}-{tag}.json"

    def get(self, path, kind: str, key: str, settings: Settings, *, allow_legacy: bool = True) -> dict | None:
        p = self._path(path, kind, key, settings)
        if allow_legacy and not p.exists():
            p = self._path(path, kind, key, settings, legacy=True)
        return json.loads(p.read_text()) if p.exists() else None

    def put(self, path, kind: str, key: str, settings: Settings, data: dict) -> None:
        p = self._path(path, kind, key, settings)
        p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=p.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                json.dump(data, f, indent=2)
                f.close()
                tmp.replace(p)
            finally:
                tmp.unlink(missing_ok=True)
