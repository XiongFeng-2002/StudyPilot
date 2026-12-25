"""Committed note browser and plain-text source panel, with no processing entry."""

import streamlit as st

from ..errors import error_summary
from .materials import note_snapshot
from .source import render_pdf_source


def position(note):
    if note.get("page") is not None:
        return "第" + "、".join(str(p) for p in note.get("pages", [note["page"]])) + "页"
    def stamp(ms):
        minutes, seconds = divmod(ms // 1000, 60)
        return f"{minutes:02}:{seconds:02}" + (f".{ms % 1000:03}" if ms % 1000 else "")
    return stamp(note["start_ms"]) + (" – " + stamp(note["end_ms"]) if note.get("end_ms") is not None else "")


def render_notes(db_path, material_id):
    ref = st.session_state.get("source_note")
    if ref and ref[0] != material_id:
        st.session_state.pop("source_note", None)
        ref = None
    st.subheader("笔记", anchor=False)
    try:
        result, selected, source = note_snapshot(db_path, material_id, ref[1] if ref else None)
    except Exception as exc:
        st.error(error_summary(exc, step="ui.notes"))
        return
    data = result.data
    if not data.get("final_note_ready"):
        st.info(result.reason or "尚无最终笔记")
        for note in data.get("notes", []):
            st.warning(note["section"] + "：" + note["text"])
        return
    if result.reason:
        st.warning(result.reason)
    if data.get("coverage_complete") is None:
        st.caption("处理覆盖未知")
    if data.get("missing_pages"):
        st.warning("未完成页：" + "、".join(map(str, data["missing_pages"])))
    if data.get("missing_segments"):
        st.warning("未完成段：" + "；".join(position(n) for n in data["missing_segments"]))
    groups = {}
    for note in data["notes"]:
        groups.setdefault(note["section"], []).append(note)
    st.caption(f"{len(groups)}章 · {len(data['notes'])}条")
    chapter = st.selectbox("章节", list(groups), key=f"note-section-{material_id}",
        on_change=lambda: st.session_state.pop("source_note", None))
    for note in groups[chapter]:
        if note["text"] in ("[本节未完成]", "[画面缺失]"):
            st.warning(note["text"])
        else:
            st.text(note["text"], width="stretch")
        if note.get("label"):
            if st.button(note["label"], key=f"source-{material_id}-{note['note_id']}",
                         icon=":material/format_quote:", help="查看原文", type="tertiary"):
                st.session_state["source_note"] = (material_id, note["note_id"])
                st.rerun()
        elif note.get("citation_error"):
            st.caption("定位不可用：" + note["citation_error"])
        st.divider()
    st.subheader("引用原文", anchor=False)
    if selected is None:
        st.info("尚未选择引用")
        return
    st.caption(selected["label"])
    st.code(position(selected), language=None, wrap_lines=True)
    if source.reason:
        st.warning(source.reason)
    if source.data.get("source_scope") in ("physical_pages", "note_sources"):
        render_pdf_source(db_path, material_id, selected, source)
    elif source.data.get("text"):
        st.caption("字幕实际区间：" + position(source.data))
        st.text(source.data["text"], width="stretch")


def render_progress(data):
    labels = {"asr": ("音频转写", "片"), "describe": ("画面处理", "段"), "summarize": ("笔记摘要", "段"),
              "paper_draft": ("论文草稿", "批"), "paper_merge": ("笔记合并", "次"),
              "describe_pdf_figures": ("图表描述", "张"), "index": ("检索索引", "次")}
    label, unit = labels.get(data.get("phase"), ("阶段处理", "项"))
    done, total = data.get("completed"), data.get("total")
    if type(done) is int and type(total) is int and total > 0 and 0 <= done <= total:
        st.progress(done / total, text=f"材料{data['material_id']} · {label} · 已完成{done} / 共{total}{unit}")
    else:
        st.caption("正在处理")
