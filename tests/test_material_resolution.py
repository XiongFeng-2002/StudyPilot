"""Directory discovery is not target selection; scripted decisions are not model evals."""
import json

import pytest

from studypilot.agent.prompt import load_system_prompt
from studypilot.agent.registry import default_registry
from test_agent_session import env, reply, tool, waiting
from test_selection_context import user_context


@pytest.mark.parametrize('query', ['scoped', 'missing', 'filtered', 'unscoped'])
def test_directory_queries_do_not_implicitly_choose_confirmation_targets(env, query):
    args = {'material_id': 999 if query == 'missing' else env.pdf}
    if query == 'filtered':
        args['status'] = 'done'
    if query == 'unscoped':
        args = {}
    session, model = env.make(tool('list_materials', **args), tool('ask_user', question='哪份材料？'), reply('已取消'))
    task_id = session.start('整理用户指定材料', selected_material_id=env.pdf)
    pending = waiting(session)['pending']
    assert pending['material_ids'] == [] and pending['authorization_scope'] == []
    user = user_context(model.calls[1][1])
    assert user['task']['material_ids'] == [] and not user['task']['authorization_scope']
    history = json.loads(model.calls[1][1][1]['content'].split('[工具历史]\n', 1)[1])
    assert history[0]['tool'] == 'list_materials'
    assert json.loads(history[0]['arguments']['text']) == args
    if query == 'scoped':
        assert json.loads(history[0]['data']['text'])['materials'][0]['title'] == '测试论文'
    session.respond(task_id, pending['wait_id'], '取消')
    assert session.wait(8) and not session.snapshot()['error']
    assert not env.stage.calls and not env.read.calls


def test_scoped_discovery_does_not_add_to_existing_explicit_targets(env):
    session, model = env.make(tool('list_materials', material_id=env.pdf), reply('已查状态'))
    session.start('查看候选', (env.video,), selected_material_id=env.pdf)
    assert session.wait(8)
    assert user_context(model.calls[-1][1])['task']['material_ids'] == [env.video]
    assert session.snapshot()['state'].task.material_ids == (env.video,)


def test_explicit_action_selection_is_preserved_not_inferred_from_query(env):
    action = {**tool('list_materials', material_id=env.pdf), 'material_ids': [env.pdf]}
    session, model = env.make(action, reply('已明确选择该材料'))
    session.start('明确选择材料')
    assert session.wait(8)
    assert user_context(model.calls[-1][1])['task']['material_ids'] == [env.pdf]
    assert not session.snapshot()['state'].task.authorization_scope


def test_reading_target_after_other_candidate_does_not_retain_candidate_id(env):
    def choose_target(messages):
        user = user_context(messages)
        assert user['task']['material_ids'] == [] and user['ui_selection']['material_id'] == env.pdf
        return tool('get_note', material_id=env.video)
    session, model = env.make(tool('list_materials', material_id=env.pdf), choose_target, reply('读取指定目标'))
    session.start('请读取测试视频笔记', selected_material_id=env.pdf)
    assert session.wait(8)
    assert user_context(model.calls[-1][1])['task']['material_ids'] == [env.video]
    assert session.snapshot()['state'].task.ui_selection['material_id'] == env.pdf


def test_confirmation_after_candidate_lookup_binds_only_explicit_target(env):
    action = {**tool('ask_user', question='是否整理测试视频？'), 'material_ids': [env.video]}
    session, _ = env.make(tool('list_materials', material_id=env.pdf), action, reply('已确认但本夹具不处理'))
    task_id = session.start('整理测试视频', selected_material_id=env.pdf)
    pending = waiting(session)['pending']
    assert pending['material_ids'] == [env.video]
    assert {s['material_id'] for s in pending['authorization_scope']} == {env.video}
    session.respond(task_id, pending['wait_id'], '确认', approve=True)
    assert session.wait(8)
    state = session.snapshot()['state']
    assert state.task.material_ids == (env.video,)
    assert {s['material_id'] for s in state.task.authorization_scope} == {env.video}
    assert not env.stage.calls


@pytest.mark.parametrize('name,args', [
    ('get_note', {}), ('search_notes', {'question': '本地夹具问题'}),
])
def test_content_tools_still_record_the_explicit_target(env, name, args):
    session, model = env.make(tool(name, material_id=env.video, **args), reply('已反馈'))
    session.start('材料内容任务', selected_material_id=env.pdf)
    assert session.wait(8)
    assert user_context(model.calls[-1][1])['task']['material_ids'] == [env.video]


def test_directory_contract_distinguishes_matching_target_from_visible_sidebar_id():
    spec = default_registry().spec('list_materials')
    text = spec.render()
    assert '已确认该ID对应用户本次目标' in text
    assert '仅知道侧栏ID不等于已定位用户点名的材料' in text
    assert '按名称找候选时不传此筛选' in text
    assert '不会自动加入任务材料或授予处理权限' in text
    assert 'has_more为true时目录未穷尽' in text
    assert '不能静默退回侧栏材料' in text
    assert {p.name for p in spec.params} == {'material_id', 'status', 'limit', 'active_after', 'active_before'}


def test_neutral_resolution_examples_define_targets_without_tool_sequences():
    policy = load_system_prompt().content
    positive = next(p for p in policy.split('\n\n') if p.startswith('【材料定位示例】'))
    counter = next(p for p in policy.split('\n\n') if p.startswith('【材料定位反例】'))
    assert '{"type":' not in positive + counter
    assert all(name not in positive + counter for name in ('get_note', 'search_notes', 'list_materials'))
    assert '目标就是27' in positive and '不能用侧栏12限制候选' in positive
    assert '不必重复查目录' in positive
    assert '实际上下文' in positive and '独立虚构场景' in positive
    assert '不是被提及的' in counter and '是否找到依据以真实工具结果为准' in counter
    assert all(s not in policy for s in ('示例材料甲', '示例材料乙', '示例材料丙', '示例材料丁'))


def test_policy_covers_global_entry_references_comparison_and_no_silent_fallback():
    text = load_system_prompt().content
    assert '顶部输入是全局助手入口，侧栏只控制当前浏览材料' in text
    assert '提及名称不等于要求切换对象' in text and '比较多份时分别定位所需材料' in text
    assert '不静默退回侧栏材料' in text and '更换材料不继承旧材料授权' in text
