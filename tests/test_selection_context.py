"""Sidebar identity is a reference snapshot, not an inferred target or consent.

Model decisions below are explicit fixtures, not real-model resolution acceptance.
"""
import json

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.prompt import build_agent_input
from studypilot.agent.registry import default_registry
from studypilot.config import ContextConfig
from studypilot.errors import ParamError
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from test_agent_session import env, reply, tool, waiting
from test_ui_agent import app


def user_context(messages):
    return json.loads(messages[1]['content'].split('[用户上下文]\n', 1)[1].split('\n\n[', 1)[0])


def test_selection_and_explicit_targets_remain_separate_even_with_zero_history():
    selection = {'material_id': 11, 'title': '界面选中论文', 'kind': 'pdf'}
    task = TaskContext('selection-test', '整理另一篇', (22,), ui_selection=selection)
    selection['title'] = 'changed after construction'
    data = build_agent_input(task.goal, default_registry(), task=task, config=ContextConfig(0, 0))
    user = user_context(data.messages)
    assert user['ui_selection'] == {'material_id': 11, 'title': '界面选中论文', 'kind': 'pdf'}
    assert user['task']['material_ids'] == [22] and not user['task']['authorization_scope']
    assert 'ui_selection' not in user['task'] and 'local_path' not in user['ui_selection']


@pytest.mark.parametrize('value', [False, [], {}, {'material_id': True, 'title': 'a', 'kind': 'pdf'},
    {'material_id': 0, 'title': 'a', 'kind': 'pdf'}, {'material_id': 1, 'title': 3, 'kind': 'pdf'},
    {'material_id': 1, 'title': 'a', 'kind': 'unknown'},
    {'material_id': 1, 'title': 'a', 'kind': 'pdf', 'local_path': 'private'}])
def test_selection_identity_rejects_malformed_or_private_fields(value):
    with pytest.raises(ParamError):
        TaskContext('t', 'goal', ui_selection=value)


def test_location_policy_describes_origin_precedence_and_ambiguity_without_sample_names():
    policy = build_agent_input('本地测试', default_registry()).messages[0]['content']
    assert '侧栏选中项' in policy and '它是指代参考，不是任务目标或处理授权' in policy
    assert '用户请求为准' in policy and '先用 list_materials 查询候选，不猜ID' in policy
    assert '没有可用参考或候选仍有歧义时用 ask_user 澄清' in policy
    assert 'Hidden Topics' not in policy and 'Example Platform' not in policy


def test_session_loads_only_public_identity_without_touching_activity(env):
    with connect(env.db) as conn:
        with conn:
            conn.execute('UPDATE materials SET title=NULL,local_path=?,last_active_at=1 WHERE id=?',
                         ('PRIVATE_PATH_SENTINEL', env.pdf))
    session, model = env.make(reply('本地夹具'))
    session.start('这篇', selected_material_id=env.pdf)
    assert session.wait(8) and not session.snapshot()['error']
    user = user_context(model.calls[0][1])
    assert user['ui_selection'] == {'material_id': env.pdf, 'title': None, 'kind': 'pdf'}
    assert user['task']['material_ids'] == [] and user['task']['authorization_scope'] == []
    assert 'PRIVATE_PATH_SENTINEL' not in json.dumps(model.calls)
    with connect(env.db) as conn:
        assert repo.get_material(conn, env.pdf)['last_active_at'] == 1


@pytest.mark.parametrize('deleted', [False, True])
def test_missing_or_deleted_selection_does_not_supply_a_stale_identity(env, deleted):
    mid = 999
    if deleted:
        mid = env.pdf
        with connect(env.db) as conn:
            with conn:
                conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (mid,))
    session, model = env.make(reply('没有选中项'))
    session.start('那篇', selected_material_id=mid)
    assert session.wait(8) and not session.snapshot()['error']
    user = user_context(model.calls[0][1])
    assert user['ui_selection'] is None and user['task']['material_ids'] == []


@pytest.mark.parametrize('invalid', [0, -1, True, '2'])
def test_invalid_ui_id_does_not_start_a_task(env, invalid):
    session, model = env.make(reply('not called'))
    with pytest.raises(ParamError):
        session.start('任务', selected_material_id=invalid)
    assert not session.snapshot()['busy'] and not model.calls


def test_ui_named_request_can_select_a_different_material_without_carrying_sidebar_target(env, monkeypatch):
    def choose_after_directory(messages):
        user = user_context(messages)
        assert user['ui_selection']['material_id'] == env.pdf
        # Reading the directory must not bind every returned candidate as a target.
        assert user['task']['material_ids'] == []
        return tool('get_note', material_id=env.video)
    session, model = env.make(tool('list_materials'), choose_after_directory, reply('已选择指定材料'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.radio[0].set_value(env.pdf).run()
    at.chat_input[0].set_value('请整理测试视频的笔记').run()
    assert session.wait(8)
    user = user_context(model.calls[0][1])
    assert user['ui_selection'] == {'material_id': env.pdf, 'title': '测试论文', 'kind': 'pdf'}
    assert user['task']['material_ids'] == []
    assert session.snapshot()['state'].task.material_ids == (env.video,)
    assert not env.stage.calls and not env.read.calls


def test_selection_does_not_implicitly_bind_confirmation_or_grant_authorization(env, monkeypatch):
    session, _ = env.make(tool('ask_user', question='哪份材料？'), reply('不处理'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.radio[0].set_value(env.pdf).run()
    at.chat_input[0].set_value('整理一下').run()
    pending = waiting(session)['pending']
    assert pending['material_ids'] == [] and pending['authorization_scope'] == []
    with pytest.raises(ParamError):
        session.respond(pending['task_id'], pending['wait_id'], '确认', approve=True)
    session.respond(pending['task_id'], pending['wait_id'], '取消')
    assert session.wait(8) and not env.stage.calls


def test_unselected_ui_clarifies_without_reading_notes_and_retains_no_selection_on_resume(env, monkeypatch):
    session, model = env.make(tool('ask_user', question='请问是哪份材料？'), reply('已收到选择'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.text_input[0].set_value('无匹配筛选夹具').run()
    at.chat_input[0].set_value('请整理那篇论文').run()
    pending = waiting(session)['pending']
    assert user_context(model.calls[0][1])['ui_selection'] is None
    assert pending['material_ids'] == [] and not pending['authorization_scope']
    # Later sidebar movement must not change this task's submission-time snapshot.
    at.text_input[0].set_value('').run()
    at.radio[0].set_value(env.pdf).run()
    session.respond(pending['task_id'], pending['wait_id'], '测试论文')
    assert session.wait(8)
    assert user_context(model.calls[1][1])['ui_selection'] is None
    assert [t['tool_name'] for t in session.snapshot()['traces']] == ['ask_user', None]


def test_new_task_takes_a_fresh_selection_snapshot_without_previous_targets(env):
    session, model = env.make(tool('get_note', material_id=env.pdf), reply('第一问完成'), reply('第二问完成'))
    first = session.start('这篇', selected_material_id=env.pdf)
    assert session.wait(8)
    assert session.snapshot()['state'].task.material_ids == (env.pdf,)
    second = session.start('另一篇', selected_material_id=env.video)
    assert session.wait(8) and second != first
    user = user_context(model.calls[-1][1])
    assert user['ui_selection']['material_id'] == env.video and user['task']['material_ids'] == []
    assert not user['task']['authorization_scope']
