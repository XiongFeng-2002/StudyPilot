"""AppTest with the real session/runtime and deterministic local clients."""
from streamlit.testing.v1 import AppTest

from test_agent_session import env, reply, tool, wait_for, waiting
from studypilot.agent.runtime import RuntimeStatus
from studypilot.tools.contract import ToolResult


def app(db):
    return AppTest.from_string(f'from studypilot.ui.app import main\nmain({str(db)!r})', default_timeout=20).run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_intent_goes_to_agent_once_and_empty_trace_has_no_shell(env, monkeypatch):
    session, model = env.make(tool('list_materials'), reply('材料已列出'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    assert not at.exception and not any(e.label.startswith('第') for e in at.expander)
    at.chat_input[0].set_value('有哪些材料').run()
    assert session.wait(8)
    for _ in range(3):
        button(at, '刷新').click().run()
    assert not at.exception and len(model.calls) == 2
    assert any('材料已列出' in e.value for e in at.markdown)
    assert len([e for e in at.expander if e.label.startswith('第')]) == 2
    assert at.chat_input[0].value is None


def test_ui_consent_is_bound_to_original_material_despite_sidebar_selection(env, monkeypatch):
    env.stage.release.clear()
    session, model = env.make({**tool('ask_user', question='是否整理该视频？'), 'material_ids': [env.video]}, tool('load_tools', group='video-notes'),
        tool('transcribe_video', material_id=env.video), reply('完成'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.radio[0].set_value(env.video).run()
    at.chat_input[0].set_value('整理视频').run()
    pending = waiting(session)['pending']
    at.run()
    assert not at.exception and not at.checkbox[0].value and not at.chat_input[0].disabled
    at.radio[0].set_value(env.pdf).run()
    at.checkbox[0].check().run()
    button(at, '确认').click().run()
    assert env.stage.entered.wait(5)
    wait_for(session, lambda v: bool(v.get('progress')))
    at.run()
    assert not at.exception and at.chat_input[0].disabled
    assert at.get('progress')[0].proto.value == 50
    assert env.stage.calls[0][1] == env.video and env.stage.calls[0][2].task_id == pending['task_id']
    for _ in range(2):
        button(at, '刷新').click().run()
    assert len(env.stage.calls) == 1 and len(model.calls) == 3
    env.stage.release.set()
    assert session.wait(8)
    at.run()
    assert not at.exception and not at.chat_input[0].disabled
    assert len(model.calls) == 4 and session.snapshot()['state'].status is RuntimeStatus.DONE


def test_free_text_reply_uses_same_task_and_does_not_grant_processing(env, monkeypatch):
    session, _ = env.make(tool('ask_user', question='需要哪部分？'), reply('已收到'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.chat_input[0].set_value('整理材料').run()
    pending = waiting(session)['pending']
    at.run()
    at.chat_input[0].set_value('只需要基础概念').run()
    assert session.wait(8)
    at.run()
    view = session.snapshot()
    assert not at.exception and view['task_id'] == pending['task_id']
    assert view['state'].task.goal == '整理材料' and not view['state'].task.authorization_scope


def test_configuration_failure_visible_and_refresh_does_not_restart(env, monkeypatch):
    calls = []
    def failed():
        calls.append(1)
        raise ValueError('本地配置夹具错误')
    session, _ = env.make(config_loader=failed)
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.chat_input[0].set_value('问个问题').run()
    assert session.wait(8)
    at.run()
    button(at, '刷新').click().run()
    assert not at.exception and any('本地配置夹具错误' in e.value for e in at.error)
    assert len(calls) == 1


def test_invalid_model_action_is_not_mislabeled_as_a_reply(env, monkeypatch):
    session, _ = env.make({'type': 'unknown'}, reply('已纠正格式'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.chat_input[0].set_value('本地纠错夹具').run()
    assert session.wait(8)
    at.run()
    assert not at.exception
    assert any(e.label.startswith('第1轮 · 模型') for e in at.expander)
    assert any(e.label.startswith('第2轮 · 回复') for e in at.expander)


def test_retrieval_warning_is_programmatic_and_clears_on_new_task(env, monkeypatch):
    monkeypatch.setattr(env.read, 'request', lambda *a, **kw: ToolResult.incomplete('证据不足', {
        'state': 'insufficient_evidence', 'retrieval_path': 'bm25',
        'fallbacks': [{'step': 'retrieval.vector'}]}))
    session, _ = env.make(tool('search_notes', question='这篇的结论？', material_id=env.pdf),
                          reply('目前无法完整回答'), reply('你好'))
    monkeypatch.setattr('studypilot.ui.chat.agent_session', lambda db: session)
    at = app(env.db)
    at.chat_input[0].set_value('这篇的结论？').run()
    assert session.wait(8)
    at.run()
    assert not at.exception and any('向量检索不可用' in e.value for e in at.warning)
    assert not any('向量检索不可用' in e.value for e in at.markdown)
    at.chat_input[0].set_value('你好').run()
    assert session.wait(8)
    at.run()
    assert not at.exception and not any('向量检索不可用' in e.value for e in at.warning)
