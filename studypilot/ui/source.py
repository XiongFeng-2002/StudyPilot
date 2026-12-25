"""Readable plain-text PDF citations and explicit physical-page context browsing."""

import html
import re

import streamlit as st

from ..errors import StudyPilotError, error_summary
from .materials import paper_page_snapshot


def readable_text(text, *, preserve_lines=False):
    text = html.unescape(re.sub(r"</?(?:sup|sub|b|i|strong|em)\b[^>]*>", "", text, flags=re.I))
    if preserve_lines:
        return text
    # These are discretionary PDF line-end hyphens; ordinary ASCII hyphens stay.
    text = re.sub(r"(?<=[A-Za-z])[\u00ad\u2010]\s*\n\s*(?=[A-Za-z])", "", text)
    paragraphs = []
    for paragraph in re.split(r"\n\s*\n", text):
        body = ""
        for line in paragraph.splitlines():
            line = line.strip()
            if not line:
                continue
            if body:
                edge = body[-1] + line[0]
                join = "" if re.search(r"[\u3400-\u9fff，。；：！？、（）]", edge) or body.endswith("-") else " "
                body += join
            body += line
        paragraphs.append(body)
    return "\n\n".join(paragraphs)


def _move_page(key, delta):
    st.session_state[key] += delta


def render_pdf_source(db_path, material_id, selected, source):
    if source.data["source_scope"] == "note_sources":
        st.caption("该条目生成时选用的原文段落；可跨页，不代表整页都属于该条目。")
        for block in source.data["blocks"]:
            st.caption(f"第{block['page']}页 · 来源段落")
            st.text(readable_text(block["text"], preserve_lines=block["type"] not in ("text", "heading", "title")),
                    width="stretch")
    else:
        for page in source.data["pages"]:
            st.caption(f"第{page['page']}页 · 来源页全文")
            st.text(readable_text(page["text"]) or "该页没有已解析正文", width="stretch")
    with st.expander("查看来源页与相邻页（补充上下文）"):
        st.caption("下面是整页正文，首尾可能跨页；翻页不会改变该条目的引用来源。")
        key = f"source-page-{material_id}-{selected['note_id']}"
        count = source.data["page_count"]
        current = st.session_state.setdefault(key, selected["page"])
        previous, following = st.columns(2)
        previous.button("上一页", key=key + "-prev", disabled=current <= 1,
                        on_click=_move_page, args=(key, -1))
        following.button("下一页", key=key + "-next", disabled=current >= count,
                         on_click=_move_page, args=(key, 1))
        page = st.selectbox("原文页", list(range(1, count + 1)), key=key,
                            format_func=lambda p: f"第{p}页")
        try:
            context = paper_page_snapshot(db_path, material_id, page)
        except StudyPilotError as exc:
            st.warning(error_summary(exc, step="ui.source"))
            return
        if context.reason:
            st.warning(context.reason)
        for block in context.data.get("blocks", []):
            st.text(readable_text(block["text"], preserve_lines=block["type"] not in ("text", "heading", "title")),
                    width="stretch")
        if context.data.get("source_scope") == "physical_pages" and not context.data.get("blocks"):
            st.text("该页没有已解析正文", width="stretch")
