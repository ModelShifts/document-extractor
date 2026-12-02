"""Pack whole pages into prompts and split oversized pages at layout boundaries."""

from collections.abc import Iterator

from .models import Document, Page
from .pdf import document_text, line_text, page_lines


def _page_parts(page: Page, limit: int) -> Iterator[tuple[Page, bool]]:
    header = len(f"[Page {page.number}]\n")
    budget = limit - header
    if budget < 1:
        raise ValueError(f"Window needs room for page {page.number} marker and at least one character")
    words = []
    used = 0
    for line in page_lines(page):
        size = len(line_text(line))
        if words and used + size > budget:
            yield page.model_copy(update={"words": words}), False
            words, used = [], 0
        if size <= budget:
            words.extend(line)
            used += size + 1
            continue
        # Even a dense single line is covered. Only an indivisible oversized
        # token needs clipping; report that loss in the result.
        for word in line:
            if words and used + len(word.text) + 3 > budget:
                yield page.model_copy(update={"words": words}), False
                words, used = [], 0
            if len(word.text) > budget:
                clipped = word.model_copy(update={"text": word.text[:budget]})
                yield page.model_copy(update={"words": [clipped]}), True
            else:
                words.append(word)
                used += len(word.text) + 3
    if words or not page.words:
        yield page.model_copy(update={"words": words}), False


def page_windows(doc: Document, limit: int) -> Iterator[tuple[Document, bool]]:
    pages = []
    used = 0
    for page in doc.pages:
        size = len(document_text(Document(path=doc.path, pages=[page])))
        if pages and used + size > limit:
            yield Document(path=doc.path, pages=pages), False
            pages, used = [], 0
        if size > limit:
            for part, truncated in _page_parts(page, limit):
                yield Document(path=doc.path, pages=[part]), truncated
        else:
            pages.append(page)
            used += size + 1
    if pages:
        yield Document(path=doc.path, pages=pages), False
