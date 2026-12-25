"""Explicit material management commands, outside model tool selection."""

import streamlit as st

from ..errors import error_summary
from ..pipeline.lifecycle import manage_material
from .chat import agent_session


def render_management_notice():
    notice = st.session_state.get('management_notice')
    if notice:
        getattr(st, notice[0])(notice[1])
        if st.button('关闭操作结果', icon=':material/close:', type='tertiary'):
            st.session_state.pop('management_notice', None)
            st.rerun()


def render_management(db, material):
    mid, generation = material['id'], material['generation']
    with st.expander('材料管理', icon=':material/settings:'):
        busy = agent_session(str(db)).snapshot()['busy']
        if material['cleanup_pending']:
            st.warning('上次清理未完成，产线已暂停，请重试原操作。')
        operation = st.selectbox('操作', ('reset', 'delete'), key=f'manage-operation-{mid}-{generation}',
            format_func=lambda value: '重新处理（清空旧产物，保留原文件）' if value == 'reset' else '删除材料及本地副本', disabled=busy)
        label = f"确认{'清空旧产物' if operation == 'reset' else '删除'}：{material['title'] or '未命名材料'}（#{mid}），不可撤销"
        confirmed = st.checkbox(label, key=f'manage-consent-{mid}-{generation}-{operation}', disabled=busy)
        if st.button('执行所选操作', icon=':material/check:', key=f'manage-apply-{mid}-{generation}', disabled=busy or not confirmed):
            try:
                with st.spinner('清理材料产物'):
                    result = manage_material(db, mid, operation, confirmed=True, generation=generation)
                if result.is_ok:
                    message = '旧产物已清空，材料待重新整理；未发起模型调用。' if operation == 'reset' else '材料及产物已删除。'
                    if result.data['external_source_retained']:
                        message += '外部原文件已保留。'
                    st.session_state['management_notice'] = ('success', f"材料 #{mid} · {material['title'] or '未命名材料'}：" + message)
                    st.session_state.pop('selected_note_id', None)
                else:
                    st.session_state['management_notice'] = ('error', f'材料 #{mid}：' + result.reason)
            except Exception as exc:
                st.session_state['management_notice'] = ('error', f'材料 #{mid}：' + error_summary(exc, step='ui.cleanup'))
            st.rerun()
