"""Canonical source labels shared by note reads and grounded-answer validation."""

from .errors import DataError
from .storage import repository


def _time(ms):
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{millis:03}"


def citation_label(location):
    mid, nid = location.get("material_id"), location.get("note_id")
    if type(mid) is not int or mid < 1 or (nid is not None and (type(nid) is not int or nid < 1)):
        raise DataError("引用缺少合法材料/条目 ID", step="answer.citation")
    start, end, page = (location.get(k) for k in ("start_ms", "end_ms", "page"))
    if page is not None:
        if type(page) is not int or page < 1 or start is not None or end is not None:
            raise DataError("引用页码非法", step="answer.citation")
        pages = location.get("pages", [page])
        if not repository.valid_note_pages(pages, page):
            raise DataError("引用来源页列表非法", step="answer.citation")
        position = "第" + "、".join(str(p) for p in pages) + "页"
    else:
        if location.get("pages") is not None or type(start) is not int or start < 0 or (end is not None and (type(end) is not int or end <= start)):
            raise DataError("引用时间非法", step="answer.citation")
        position = _time(start) + ("-" + _time(end) if end is not None else "")
    return f"[材料{mid}" + (f"/条目{nid}" if nid is not None else "") + f"/{position}]"


def note_location(row):
    location = {"material_id": row["material_id"], "note_id": row["id"], **{k: row[k] for k in ("start_ms", "end_ms", "page")}}
    if row["page"] is not None:
        pages = repository.note_pages(row)
        if len(pages) > 1:
            location["pages"] = pages
    label = citation_label(location)
    duration = row["duration_ms"]
    if ((row["kind"] == "video" and (row["page"] is not None or (duration is not None and
            (type(duration) is not int or duration <= 0 or row["start_ms"] >= duration or
             (row["end_ms"] is not None and row["end_ms"] > duration)))))
            or (row["kind"] == "pdf" and row["page"] is None) or row["kind"] not in ("video", "pdf")):
        raise DataError("笔记定位与材料类型/时长不一致", step="answer.citation")
    return location, label
