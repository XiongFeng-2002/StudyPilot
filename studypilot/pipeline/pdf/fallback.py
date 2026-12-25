"""Local, text-only PDF fallback; no OCR or column-order heuristics."""

from ...errors import DataError
from ...net.budget import remaining_seconds
from .blocks import PdfBlock


DEGRADED_WARNING = "降级解析，阅读顺序可能偏差"


def extract_text(source):
    import pdfplumber
    from pdfplumber.utils.exceptions import PdfminerException

    blocks = []
    try:
        with pdfplumber.open(source) as document:
            for page in document.pages:
                remaining_seconds()
                blocks.append(PdfBlock(page.extract_text() or "", "text", page.page_number))
                page.close()
    except (PdfminerException, OSError, ValueError) as exc:
        raise DataError("pdfplumber 无法读取 PDF，未保存不完整正文", step="pdf.fallback", service="pdfplumber") from exc
    if not any(block.text.strip() for block in blocks):
        raise DataError("PDF 未提取到可读文本，可能需要 OCR；当前降级后端不支持", step="pdf.fallback", service="pdfplumber")
    return blocks
