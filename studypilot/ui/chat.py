"""Intent, waiting interaction and persisted trace rendering."""

import streamlit as st

from ..agent.session import AgentSession
from ..agent.runtime import RuntimeStatus
from ..agent.context import retrieval_status
from ..errors import error_summary
from .notes import render_progress


@st.cache_resource(scope='session', on_release=lambda session: session.close(), show_spinner=False)
def agent_session(db_path):
    return AgentSession(db_path)


def render_confirmation(pending, *, disabled=False):
    """Return a bound reply; the caller separately handles explicit processing consent."""
    st.warning(pending['question'])
    previous = st.session_state.get('confirmation_reply', {})
    same = disabled or all(previous.get(k) == pending[k] for k in ('task_id', 'wait_id'))
    yes, no = st.columns(2)
    approved = yes.button('确认', icon=':material/check:', key=f"yes-{pending['task_id']}-{pending['wait_id']}", disabled=same)
    declined = no.button('取消', icon=':material/close:', key=f"no-{pending['task_id']}-{pending['wait_id']}", disabled=same)
    if approved or declined:
        return dict(task_id=pending['task_id'], wait_id=pending['wait_id'], material_ids=list(pending['material_ids']),
                    reply='确认' if approved else '取消')
    return None


@st.fragment(run_every='2s')
def render_agent(db_path):
    session = agent_session(str(db_path))
    view = session.snapshot()
    pending = view['pending']
    st.subheader('学习助手', anchor=False)
    with st.container():
        message = st.chat_input('输入任务或问题', key='agent_intent',
            disabled=view['busy'] and (pending is None or view['reply_pending']))
    if message:
        try:
            if pending:
                session.respond(pending['task_id'], pending['wait_id'], message)
            else:
                mid = st.session_state.get('selected_material_id')
                session.start(message, selected_material_id=mid)
            st.rerun()
        except Exception as exc:
            st.error(error_summary(exc, step='ui.agent'))
    for row in view['messages']:
        with st.chat_message(row['role']):
            st.markdown(row['content'])
    if view['error']:
        st.error(view['error'])
    state = view['state']
    status = retrieval_status(state.history) if state else None
    if status and status['degraded']:
        message = ('本次笔记检索的向量检索不可用，已使用关键词检索。'
                   if status['retrieval_path'] == 'bm25' and status['vector_unavailable']
                   else '本次笔记检索使用了降级结果。')
        st.warning(message + '检索覆盖可能不完整；后续原文核对不代表检索服务已恢复。')
    if view['busy'] and pending is None:
        progress = (view.get('progress') or {}).get('data', {})
        if progress:
            render_progress(progress)
        else:
            st.caption('正在执行')
    if pending:
        scopes = pending['authorization_scope']
        approve = False
        if scopes:
            st.caption('；'.join(f"材料{s['material_id']}：" + '、'.join(s['operations']) for s in scopes))
            approve = st.checkbox('授权按已有产物继续整理以上材料（可能产生费用，金额未知）',
                key=f"approval-{pending['wait_id']}", disabled=view['reply_pending'])
        answer = render_confirmation(pending, disabled=view['reply_pending'])
        if answer and not view['reply_pending']:
            try:
                session.respond(answer['task_id'], answer['wait_id'], answer['reply'], approve=approve and answer['reply'] == '确认')
                st.session_state['confirmation_reply'] = answer
                st.rerun()
            except Exception as exc:
                st.error(error_summary(exc, step='ui.agent.reply'))
    if view['traces']:
        st.subheader('执行轨迹', anchor=False)
        for row in view['traces']:
            name = row['tool_name'] or ('回复' if row.get('answer') else '模型')
            label = f"第{row['turn']}轮 · {name} · {row.get('status', '')} · {row['latency_ms']}ms"
            with st.expander(label):
                st.json({'参数': row['arguments'], '结果': row.get('result'), '错误': row['error'],
                         '提示词版本': row.get('prompt_version'), '协议版本': row.get('action_protocol_version')})
