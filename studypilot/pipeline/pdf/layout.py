"""Structural scan checks and local figure crops; no OCR or layout repair."""

import hashlib
from io import BytesIO
import threading

import pdfplumber
from pdfplumber.utils.exceptions import PdfminerException

from ...errors import DataError
from ...net.budget import remaining_seconds
from .mineru import _directory, _json, _save_bytes


_render_lock = threading.Lock()  # PDFium calls cannot overlap across threads, even for different files.


def inspect_pdf(source):
    images, graphic_pages = [], []
    try:
        with pdfplumber.open(source) as document:
            for page in document.pages:
                remaining_seconds()
                chars = [c for c in page.chars if c["text"].strip()]
                body = [c for c in chars if page.height * .08 < c["top"] < page.height * .92]
                large_raster = any(i["width"] >= page.width * .8 and i["height"] >= page.height * .8 for i in page.images)
                vectors = bool(page.curves or page.lines or page.rects)
                if (large_raster and not body) or (page.images and not chars and not vectors):
                    raise DataError(f"第{page.page_number}页疑似扫描页/纯位图页，当前不支持；不使用VLM做整页正文OCR", step="pdf.scan")
                if not chars and vectors:
                    graphic_pages.append(page.page_number)
                for image in page.images:
                    bbox = [max(0, min(1000, v)) for v in (
                        image["x0"] / page.width * 1000, image["top"] / page.height * 1000,
                        image["x1"] / page.width * 1000, image["bottom"] / page.height * 1000)]
                    if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                        images.append({"page": page.page_number, "bbox": bbox, "block_index": None})
                page.close()
            return {"page_count": len(document.pages), "image_regions": images, "graphic_pages": graphic_pages}
    except (PdfminerException, OSError, ValueError) as exc:
        raise DataError("PDF 无法打开或已加密，不能检查文本层和图表", step="pdf.inspect") from exc


def render_figure(source, figure, path):
    with _render_lock, pdfplumber.open(source) as document:
        page_number = figure["page"]
        if type(page_number) is not int or not 1 <= page_number <= len(document.pages):
            raise DataError("图表缺少有效页码，不能猜测原图", step="pdf.figure")
        page = document.pages[page_number - 1]
        bbox = figure["bbox"]
        if bbox is not None:
            page = page.crop((bbox[0] * page.width / 1000, bbox[1] * page.height / 1000,
                              bbox[2] * page.width / 1000, bbox[3] * page.height / 1000))
        image = page.to_image(resolution=144, antialias=True, force_mediabox=True).original
        output = BytesIO()
        image.save(output, format="PNG")
        _save_bytes(path, output.getvalue())


def blocks_digest(db_path, material_id):
    path = _directory(db_path, material_id) / "blocks.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read_document(db_path, material_id):
    path = _directory(db_path, material_id) / "document.json"
    if not path.is_file():
        return None
    data = _json(path)
    if data.get("version") != 1 or data.get("blocks_sha256") != blocks_digest(db_path, material_id):
        raise DataError("PDF 图表缓存与正文不匹配，请核对产物，不猜测归属", step="pdf.cache")
    figures = data.get("figures")
    if (type(data.get("page_count")) is not int or data["page_count"] < 1 or not isinstance(figures, list)
            or any(not isinstance(f, dict) or not {"page", "bbox", "description", "model", "block_index"} <= f.keys()
                   or f["description"] is not None and not isinstance(f["description"], str) for f in figures)):
        raise DataError("PDF 图表缓存结构无效", step="pdf.cache")
    return data
