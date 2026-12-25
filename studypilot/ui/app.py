"""Material workbench with the session-owned Agent intent/trace panel."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from studypilot.errors import error_summary
from studypilot.pipeline.ingest import PDF_EXTENSIONS, VIDEO_EXTENSIONS
from studypilot.storage.db import DEFAULT_DB_PATH
from studypilot.ui.materials import initialize, material_snapshot, upload_material
from studypilot.ui.chat import render_agent, render_confirmation
from studypilot.ui.notes import render_notes
from studypilot.ui.lifecycle import render_management, render_management_notice


STATUS = {"received": "接收中", "probing": "探测中", "ready": "待整理", "processing": "处理中", "done": "已完成", "failed": "失败"}
STYLE = """<style>
[data-testid="stSidebar"] {border-right:1px solid #e0e5e9;}
.block-container {padding-top:2rem;max-width:1100px;}
h1 {font-size:1.8rem!important;} h2 {font-size:1.25rem!important;overflow-wrap:anywhere;}
[data-testid="stMetricValue"] {font-size:1.15rem;}
[data-testid="stRadio"] p {overflow-wrap:anywhere;white-space:normal;}
button {border-radius:4px!important;}
</style>"""


def _index_state(row):
    return " · ".join(name for key, name in (("bm25_index_complete", "BM25已建"),
                       ("vector_index_complete", "向量已建")) if row[key]) or "未建索引"


def _snapshot(db):
    try:
        return material_snapshot(db)
    except Exception as exc:
        st.error(error_summary(exc, step="ui.materials"))
        return None


def _upload(db):
    with st.expander("添加材料", icon=":material/upload_file:", expanded=True):
        epoch = st.session_state.get("upload_epoch", 0)
        with st.form(f"upload-{epoch}", border=False):
            file = st.file_uploader("文件", type=sorted(ext[1:] for ext in VIDEO_EXTENSIONS | PDF_EXTENSIONS),
                                    label_visibility="collapsed")
            submitted = st.form_submit_button("导入材料", icon=":material/upload:", width="stretch")
        if submitted and file is not None:
            try:
                with st.spinner("接收材料"):
                    mid = upload_material(db, file.getvalue(), file.name)
                st.session_state.update(selected_material_id=mid, material_choice=mid, notice=("success", "材料已接收"))
            except Exception as exc:
                st.session_state["notice"] = ("error", error_summary(exc, step="ui.upload"))
            st.session_state["upload_epoch"] = epoch + 1
            st.rerun()
        elif submitted:
            st.warning("请选择文件")
    notice = st.session_state.get("notice")
    if notice:
        getattr(st, notice[0])(notice[1])
        if st.button("关闭提示", icon=":material/close:", type="tertiary"):
            st.session_state.pop("notice", None)
            st.rerun()


@st.fragment(run_every="3s")
def _material_list(db):
    rows = _snapshot(db)
    if rows is None:
        return
    st.subheader("材料", anchor=False)
    search = st.text_input("搜索材料", placeholder="搜索材料", label_visibility="collapsed", key="material_search")
    status = st.selectbox("状态", ["all", *STATUS], format_func=lambda value: STATUS.get(value, "全部状态"),
                          label_visibility="collapsed", key="material_status")
    visible = [m for m in rows if (status == "all" or m["status"] == status) and search.casefold() in (m["title"] or "").casefold()]
    st.caption(f"{len(visible)} / {len(rows)} 份材料")
    if not visible:
        st.info("暂无材料" if not rows else "没有匹配的材料")
        if st.session_state.get("selected_material_id") is not None:
            st.session_state["selected_material_id"] = None
            st.rerun()
        return
    ids = [m["id"] for m in visible]
    if st.session_state.get("material_choice") not in ids:
        st.session_state["material_choice"] = ids[0]
    by_id = {m["id"]: m for m in visible}

    def label(mid):
        m = by_id[mid]
        return f"{m['title'] or '未命名材料'} · #{mid}"

    captions = [f"{'清理未完成' if m['cleanup_pending'] else STATUS.get(m['status'], m['status'])} · {'有笔记' if m['final_note_ready'] else '无笔记'} · {_index_state(m)}" for m in visible]
    selected = st.radio("选择材料", ids, format_func=label, captions=captions, key="material_choice", label_visibility="collapsed")
    if selected != st.session_state.get("selected_material_id"):
        st.session_state["selected_material_id"] = selected
        st.rerun()


@st.fragment(run_every="3s")
def _material_detail(db):
    rows = _snapshot(db)
    if rows is None:
        return
    selected = next((m for m in rows if m["id"] == st.session_state.get("selected_material_id")), None)
    st.title("材料库")
    render_management_notice()
    if selected is None:
        st.info("尚未选择材料" if rows else "暂无材料")
        return
    st.caption(f"当前浏览 · 材料 {selected['id']} · {'PDF' if selected['kind'] == 'pdf' else '视频'}")
    st.header(selected["title"] or "未命名材料", anchor=False)
    state, notes, indexes = st.columns([1, 1, 2])
    state.metric("处理状态", '清理未完成' if selected['cleanup_pending'] else STATUS.get(selected["status"], selected["status"]))
    notes.metric("最终笔记", "已保存" if selected["final_note_ready"] else "未生成")
    indexes.metric("检索索引", _index_state(selected))
    st.divider()
    fields = [{"项目": "最近活动", "内容": datetime.fromtimestamp(selected["last_active_at"], ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")},
              {"项目": "材料类型", "内容": "PDF" if selected["kind"] == "pdf" else "视频"}]
    if selected["duration_ms"] is not None:
        seconds = selected["duration_ms"] // 1000
        fields.append({"项目": "视频时长", "内容": f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"})
    st.dataframe(fields, hide_index=True, width="stretch")
    render_management(db, selected)
    if selected['cleanup_pending']:
        return
    render_notes(db, selected["id"])
    pending = st.session_state.get("pending_confirmation")
    if pending:
        answer = render_confirmation(pending)
        if answer:
            st.session_state["confirmation_reply"] = answer
            st.rerun()


def main(db_path=DEFAULT_DB_PATH):
    st.set_page_config(page_title="StudyPilot", page_icon=":material/school:", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    db = Path(db_path).resolve()
    try:
        initialize(db)
    except Exception as exc:
        st.error(error_summary(exc, step="ui.start"))
        return
    with st.sidebar:
        st.header("StudyPilot", anchor=False)
        _upload(db)
        st.button("刷新", icon=":material/refresh:", help="重新读取材料状态", width="stretch")
        _material_list(db)
    render_agent(db)
    _material_detail(db)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    main(parser.parse_args().db)
