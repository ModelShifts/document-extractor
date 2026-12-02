"""Chat model backends.

``api``: any OpenAI-compatible ``/v1/chat/completions`` endpoint.
``hf``:  a local ``transformers`` causal LM (default Qwen/Qwen2.5-7B-Instruct).

Both expose ``complete(messages) -> str``. Decoding is greedy (temperature 0).
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Protocol

from .config import Settings

Message = dict[str, str]


class LLM(Protocol):
    name: str
    max_new_tokens: int

    def complete(self, messages: list[Message], max_new_tokens: int | None = None) -> str: ...


class OutputLengthError(ValueError):
    """The backend ended generation at its token budget."""


class APIChat:
    def __init__(self, settings: Settings):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("MS_BACKEND=api needs the 'api' extra: pip install -e '.[api]'") from exc
        self.client = OpenAI(base_url=settings.api_base, api_key=settings.api_key or "not-needed",
                             timeout=settings.http_timeout, max_retries=settings.http_retries)
        self.json_mode = True
        self.name = settings.model
        self.max_new_tokens = settings.max_new_tokens

    def complete(self, messages: list[Message], max_new_tokens: int | None = None) -> str:
        return self._request(messages, max_new_tokens)

    def _request(self, messages: list[Message], max_new_tokens: int | None = None,
                 *, check_length: bool = False, **options: Any) -> str:
        response = self.client.chat.completions.create(
            model=self.name,
            messages=messages,
            temperature=0,
            **options,
            max_tokens=max_new_tokens or self.max_new_tokens,
        )
        choice = response.choices[0]
        if check_length and choice.finish_reason == "length":
            raise OutputLengthError("Model output reached its token budget")
        return choice.message.content or ""

    def complete_json(self, messages: list[Message], max_new_tokens: int | None = None) -> str:
        """Request JSON mode where the endpoint supports it."""
        from openai import APIStatusError

        if not self.json_mode:
            return self._request(messages, max_new_tokens, check_length=True)
        try:
            return self._request(messages, max_new_tokens, check_length=True, response_format={"type": "json_object"})
        except APIStatusError as exc:
            detail = str(exc).lower()
            if exc.status_code not in (400, 422, 501) or not any(
                term in detail for term in ("response_format", "response format", "json mode", "json_object")
            ):
                raise
            self.json_mode = False
        return self._request(messages, max_new_tokens, check_length=True)


class HFChat:
    def __init__(self, settings: Settings):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("MS_BACKEND=hf needs the 'hf' extra: pip install -e '.[hf]'") from exc
        self._torch = torch
        self.name = settings.hf_model
        self.max_new_tokens = settings.max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForCausalLM.from_pretrained(self.name, dtype=dtype).to(self.device).eval()

    def complete(self, messages: list[Message], max_new_tokens: int | None = None) -> str:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = out[0][inputs["input_ids"].shape[1]:]
        if len(generated) == (max_new_tokens or self.max_new_tokens):
            stop = self.model.generation_config.eos_token_id
            stop_ids = stop if isinstance(stop, list) else [stop]
            if int(generated[-1]) not in stop_ids:
                raise OutputLengthError("Model output reached its token budget")
        return self.tokenizer.decode(generated, skip_special_tokens=True)


_CACHE: dict[tuple, Any] = {}


def get_llm(settings: Settings) -> LLM:
    """Build (and memoise) the chat model for the configured backend."""
    settings.validate()
    key = ("llm", settings.backend, settings.model_name, settings.api_base,
           settings.max_new_tokens, settings.http_timeout, settings.http_retries)
    if key not in _CACHE:
        _CACHE[key] = APIChat(settings) if settings.backend == "api" else HFChat(settings)
    return _CACHE[key]


def get_ocr(settings: Settings):
    """Return an OCR engine for the backend, or ``None`` if none is configured."""
    key = ("ocr", settings.backend, settings.hf_ocr_model, settings.vision_model,
           settings.api_base, settings.http_timeout, settings.http_retries)
    if key in _CACHE:
        return _CACHE[key]
    if settings.backend == "hf":
        from .ocr import Florence2OCR

        engine = Florence2OCR(settings.hf_ocr_model)
    elif settings.vision_model:
        from .ocr import APIVisionOCR

        chat = get_llm(settings)
        engine = APIVisionOCR(chat.client, settings.vision_model)  # type: ignore[attr-defined]
    else:
        engine = None
    _CACHE[key] = engine
    return engine


def parse_json_object(text: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply (tolerates code fences and chatter)."""
    def invalid_constant(token: str) -> None:
        raise ValueError(f"{token} is not a JSON number")

    decoder = json.JSONDecoder(parse_float=Decimal, parse_constant=invalid_constant)
    opener = re.compile(r"[\[{]")
    offset = 0
    while match := opener.search(text, offset):
        if match.group() == "{":
            data, _ = decoder.raw_decode(text, match.start())
            return data
        try:
            _, offset = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            # Skip a prose marker such as "[Page 1]", but never extract an
            # inner row from a malformed top-level JSON array.
            marker = re.match(r"\[[^\[\]{}]*\]", text[match.start():])
            if not marker:
                raise ValueError("model reply must contain a JSON object")
            offset = match.start() + marker.end()
    raise ValueError("model reply must contain a JSON object")
