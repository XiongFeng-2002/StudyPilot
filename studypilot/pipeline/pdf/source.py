"""Read physical-page text from saved parsing results, never merged paragraphs or VLM."""

import json
from zipfile import BadZipFile, ZipFile

from ...errors import DataError
from .mineru import _directory, read_cached_blocks
from .parser import read_parse_state


def _block_text(block):
    if not isinstance(block, dict):
        raise ValueError("invalid block")
    parts = []
    for line in block.get("lines", []):
        spans = []
        for span in line["spans"]:
            value = span.get("html", span.get("content", ""))
            if not isinstance(value, str):
                raise ValueError("invalid span text")
            if value:
                spans.append(value)
        if spans:
            parts.append(" ".join(spans))
    parts.extend(_block_text(child) for child in block.get("blocks", []))
    return "\n".join(part for part in parts if part)


def read_cached_page_blocks(db_path, material_id):
    """Keep unmerged physical blocks; headings are parser hints, not a chapter tree."""
    blocks = read_cached_blocks(db_path, material_id)
    if blocks is None:
        return None
    state = read_parse_state(db_path, material_id)
    try:
        if state["backend"] == "pdfplumber":
            # The fallback already saves exactly one block per physical page.
            if [b.page for b in blocks] != list(range(1, len(blocks) + 1)):
                raise ValueError("invalid fallback pages")
            return [[{"type": "text", "text": text} for text in b.text.split("\n\n") if text.strip()] for b in blocks]
        archive = _directory(db_path, material_id) / "result.zip"
        if not archive.is_file():
            return None
        with ZipFile(archive) as zipped:
            if "layout.json" not in zipped.namelist():
                return None
            pages = json.loads(zipped.read("layout.json"))["pdf_info"]
        if not isinstance(pages, list) or not pages:
            raise ValueError("invalid pages")
        headings = {b.text.strip() for b in blocks if b.type == "heading" and b.text.strip()}
        result = []
        for index, page in enumerate(pages):
            if type(page["page_idx"]) is not int or page["page_idx"] != index or not isinstance(page["preproc_blocks"], list):
                raise ValueError("invalid physical page")
            # preproc_blocks precede cross-page paragraph merging; retain their reading order.
            content = []
            for block in page["preproc_blocks"]:
                text = _block_text(block)
                if text:
                    kind = "heading" if block.get("type") in ("title", "heading") or text.strip() in headings else block.get("type", "text")
                    content.append({"type": kind, "text": text})
            result.append(content)
        return result
    except (BadZipFile, ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        raise DataError("PDF 逐页原文缓存无效，不使用合并块或笔记猜测页码", step="pdf.source") from exc


def read_cached_pages(db_path, material_id):
    state = read_parse_state(db_path, material_id)
    if state is not None and state["backend"] == "pdfplumber":
        blocks = read_cached_blocks(db_path, material_id)
        if blocks is not None and [b.page for b in blocks] == list(range(1, len(blocks) + 1)):
            return [b.text for b in blocks]
    pages = read_cached_page_blocks(db_path, material_id)
    return ["\n\n".join(b["text"] for b in page) for page in pages] if pages is not None else None
