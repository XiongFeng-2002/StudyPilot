"""Parser-independent blocks; the MinerU adapter preserves the supplied reading order."""

from dataclasses import dataclass
import math

from ...errors import DataError


@dataclass(frozen=True)
class PdfBlock:
    text: str
    type: str
    page: int | None
    bbox: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        if (not isinstance(self.text, str) or not isinstance(self.type, str) or not self.type
                or self.page is not None and (type(self.page) is not int or self.page < 1)):
            raise DataError("PDF 块需要文本、类型及正整数页码或空页码", step="pdf.blocks")
        if self.bbox is not None:
            if (not isinstance(self.bbox, (tuple, list)) or len(self.bbox) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in self.bbox)
                    or not (0 <= self.bbox[0] <= self.bbox[2] <= 1000 and 0 <= self.bbox[1] <= self.bbox[3] <= 1000)):
                raise DataError("PDF bbox 须为 0–1000 的有序坐标", step="pdf.blocks")
            object.__setattr__(self, "bbox", tuple(self.bbox))


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(v for v in value if isinstance(v, str))
    return ""


def map_content_list(items):
    """Adapt cloud API content_list v1, not middle.json or the nested v2 format."""
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise DataError("MinerU content_list 必须是平铺的对象列表", step="pdf.map", service="MinerU")
    blocks = []
    types = {"text": "text", "equation": "formula", "table": "table", "image": "figure",
             "chart": "figure", "code": "code", "list": "list", "header": "header", "footer": "footer",
             "page_number": "page_number", "page_footnote": "footnote", "aside_text": "aside"}
    for item in items:
        kind = types.get(item.get("type") if isinstance(item.get("type"), str) else "", "unknown")
        if kind == "text" and type(item.get("text_level")) is int and item["text_level"] > 0:
            kind = "heading"
        if kind in ("table", "figure", "code"):
            prefix = {"table": "table", "figure": "image" if item.get("type") == "image" else "chart", "code": "code"}[kind]
            text = "\n".join(part for value in (item.get(prefix + "_caption"), item.get(prefix + "_body"),
                                               item.get(prefix + "_footnote")) if (part := _text(value)))
        else:
            text = _text(item.get("list_items") if kind == "list" else item.get("text"))
        page = item.get("page_idx")
        page = page + 1 if type(page) is int and page >= 0 else None
        try:
            block = PdfBlock(text, kind, page, item.get("bbox"))
        except DataError:
            block = PdfBlock(text, kind, page)  # Invalid optional geometry must not discard readable text.
        blocks.append(block)
    return blocks
