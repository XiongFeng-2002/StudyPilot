"""Tests: formal method, independent generation and local tool flow."""
from dataclasses import replace
import json

import pytest
import yaml

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.prompt import build_agent_input
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import ContextConfig
from studypilot.pipeline import notes
from studypilot.skills.loader import SkillLoader
from studypilot.skills.video import video_generation
from studypilot.storage import repository as repo
from studypilot.tools.video import NAMES, VideoTools
from test_runtime import Model, tool, reply
from test_video_skill import CONFIG, SUMMARY, model
from test_video_stages import env, through


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected loader, model, or legacy whole-flow call")


def test_formal_operation_method_has_minimal_discovery_and_real_tool_instructions():
    loader = SkillLoader()
    method = loader.get("video-notes")
    assert set(method) == {"name", "description", "version", "content"}
    assert method["version"] == "v9"
    frontmatter = yaml.safe_load(method["content"].split("---", 2)[1])
    assert frontmatter == {key: method[key] for key in ("name", "description", "version")}
    for name in (*NAMES, "load_tools", "list_materials", "get_note", "ask_user", "read_source"):
        assert name in method["content"]
    for rule in ("wait_for=processing", "coverage_complete", "missing_segments", "不回头调用 ASR/VLM",
                 "degraded", "字幕", "reply 仅用于结束", "价格未知", "毫秒"):
        assert rule in method["content"]
    assert "output_contract" not in method["content"]
    registry = default_registry(skill_loader=loader)
    context = build_agent_input("Organize a video", registry).messages[1]["content"]
    assert method["content"] not in context and "transcribe_video" not in context
    assert "video-notes" in context and "video-segment-v1" not in context


def test_formal_v9_discovery_and_parallel_usage_sections_survive_progressive_loading():
    loader = SkillLoader()
    method = loader.get("video-notes")
    registry = default_registry(skill_loader=loader)
    before = build_agent_input("Organize an unprocessed video", registry).messages[1]["content"]
    metadata = json.loads(before.split("[Skill 元数据]\n", 1)[1].split("\n\n[", 1)[0])
    video = next(m for m in metadata if m["name"] == "video-notes")
    assert video == {"name": method["name"], "description": method["description"]}
    assert "何时使用：" in video["description"] and "何时不使用：" in video["description"]
    assert "## 何时使用" not in before and "## 何时不使用" not in before
    loaded = registry.invoke("load_skill", {"name": method["name"]})
    context = render_context("Continue", registry, history=[ToolObservation(1, "load_skill", loaded)],
                             config=ContextConfig(0, 0))
    visible = json.loads(context.split("[已加载 Skill]\n", 1)[1].split("\n\n[", 1)[0])
    assert visible == [{"name": method["name"], "version": "v9", "content": method["content"]}]
    headings = [line for line in visible[0]["content"].splitlines() if line.startswith("## ")]
    assert headings[:3] == ["## 何时使用", "## 何时不使用", "## 加载与确认"]


def test_discovery_description_separates_function_trigger_and_exclusion_before_loading():
    method = SkillLoader().get("video-notes")
    expected = ("将视频整理为按话题组织、带时间定位的笔记。 "
                "何时使用：需要生成、整理或补齐视频笔记。 "
                "何时不使用：仅做内容问答、阅读已有笔记或核对原文。")
    assert method["description"] == expected
    context = build_agent_input("Organize the video", default_registry()).messages[1]["content"]
    metadata = json.loads(context.split("[Skill 元数据]\n", 1)[1].split("\n\n[", 1)[0])
    assert {"name": "video-notes", "description": expected} in metadata
    assert method["content"] not in context and "[已加载 Skill]" not in context


@pytest.mark.parametrize("goal", ["整理视频笔记", "补齐中断的视频笔记", "整理视频笔记，然后解释其中的问题"])
def test_loaded_video_method_only_instructs_organization_even_for_a_combined_goal(goal):
    registry = default_registry()
    loaded = registry.invoke("load_skill", {"name": "video-notes"})
    agent_input = build_agent_input(goal, registry, task=TaskContext("scope-check", goal),
        history=[ToolObservation(1, "load_skill", loaded)], config=ContextConfig(0, 0))
    context = agent_input.messages[1]["content"]
    method = json.loads(context.split("[已加载 Skill]\n", 1)[1].split("\n\n[", 1)[0])[0]
    assert method["version"] == "v9"
    assert "本方法只负责视频整理与笔记交付，不执行内容问答" in method["content"]
    assert "由主 Agent 根据用户原始目标另行判断" in method["content"]
    assert all(value not in method["content"] for value in ("knowledge", "search_notes", "后续问答", "补齐处理再回答"))
    assert "search_notes只返回证据和检索状态" in agent_input.messages[0]["content"]
    assert "search_notes" in registry and all(name not in registry for name in NAMES)


def test_loaded_method_delivers_scope_based_confirmation_and_fact_based_handoff_rules():
    registry = default_registry()
    loaded_result = registry.invoke("load_skill", {"name": "video-notes"})
    context = build_agent_input("交付视频笔记", registry, config=ContextConfig(0, 0),
        history=[ToolObservation(1, "load_skill", loaded_result)]).messages[1]["content"]
    loaded = json.loads(context.split("[已加载 Skill]\n", 1)[1].split("\n\n[", 1)[0])[0]
    assert loaded["version"] == "v9"
    content = loaded["content"]
    assert all(rule in content for rule in ("不估计处理耗时", "材料自身时长", "不编造报价或结算方式",
        "处理段与笔记章节不是一回事", "section 去重统计", "不把转写和画面描述已保存说成它们都已进入检索索引",
        "对照工具结果核对数量、覆盖与能力", "不确定的数量可省略"))
    assert "transcribe_video" not in registry and "generate_video_notes" not in registry


def test_method_separates_visual_references_from_speech_without_changing_discovery():
    method = SkillLoader().get("video-notes")
    assert method["version"] == "v9"
    handoff = method["content"].split("## 整理交付", 1)[1]
    assert all(rule in handoff for rule in ("text/segments是字幕", "visual_groups是整组采样帧的VLM描述",
        "保留组ID与原采样范围", "只有画面描述时明确字幕不可用", "不给画面描述套字幕原文引用", "冲突仍以字幕为主"))
    assert "画面描述" not in method["description"]


def test_formal_v9_stage_needs_share_one_tool_prerequisite():
    content = SkillLoader().get("video-notes")["content"]
    common, selection = content.split("## 判断需要补齐的阶段\n", 1)
    selection = selection.split("## 等待与异常分支", 1)[0]
    assert all(rule in common for rule in ("阶段工具名只是流程引用", "先检查当前工具清单", "成功后以返回的工具说明和参数为准",
               "工具已在清单中时不重复加载", "用户确认或授权范围也不代表工具已经加载"))
    assert content.count('load_tools(group="video-notes")') == 1
    assert "以下条件只判断需要哪个阶段，不是立即调用指令" in selection
    assert "统一满足上面的工具加载与用户确认要求" in selection
    for name in NAMES:
        rule = next(line for line in selection.splitlines() if name in line)
        assert "需要" in rule and "调用 " + name not in rule


@pytest.mark.parametrize("authorized", [False, True])
def test_loaded_v9_prerequisite_is_visible_without_tool_activation_or_authority_changes(authorized):
    task = TaskContext("v9-prerequisite", "Organize the video", (7,),
        authorization_scope=({"material_id": 7, "operations": ["generate_video_notes"]},) if authorized else ())
    method = SkillLoader().get("video-notes")

    def inspect(messages):
        context = messages[1]["content"]
        visible = json.loads(context.split("[已加载 Skill]\n", 1)[1].split("\n\n[", 1)[0])
        assert visible == [{"name": "video-notes", "version": "v9", "content": method["content"]}]
        assert "以下条件只判断需要哪个阶段" in visible[0]["content"]
        tools = context.split("[工具清单]\n", 1)[1].split("\n\n[", 1)[0]
        assert all("工具：" + name + "\n" not in tools for name in NAMES)
        return reply("Method loaded only; no processing.")

    selector = Model(json.dumps({"type": "tool", "name": "load_skill", "arguments": {"name": "video-notes"}}), inspect)
    runtime = AgentRuntime(task, default_registry(), CONFIG, model=selector, context_config=ContextConfig(0, 0))
    first = runtime.step()
    assert first.status is RuntimeStatus.READY and first.task.authorization_scope == task.authorization_scope
    assert all(name not in runtime.registry for name in NAMES)
    assert runtime.step().status is RuntimeStatus.DONE and len(selector.calls) == 2


def test_generation_never_discovers_or_embeds_the_operation_method(monkeypatch):
    method = SkillLoader().get("video-notes")["content"]
    monkeypatch.setattr(SkillLoader, "__init__", forbidden)
    calls = model(monkeypatch, [{**SUMMARY, "prompt_version": "forged"}])
    summary = notes.summarize_segment("synthetic transcript", [], CONFIG)
    assert summary.prompt_version == "video-segment-v1" and summary.skill_name is summary.skill_version is None
    assert method not in calls[0]["messages"][0]["content"]
    assert "load_tools" not in calls[0]["messages"][0]["content"]


@pytest.mark.parametrize("stage", ("segment", "merge"))
def test_stage_declaration_is_a_snapshot_without_skill_identity(stage):
    first = video_generation(stage)
    original = video_generation(stage)
    first["prompt"] = "changed"
    first["output_contract"].clear()
    first["verify"].clear()
    assert video_generation(stage) == original
    assert not {"name", "description", "applies_when", "version"} & set(original)
    assert original["prompt_version"] == "video-" + stage + "-v1"


@pytest.mark.parametrize("stage", ("segment", "merge"))
@pytest.mark.parametrize("bad", (None, "", 3))
def test_video_stage_rejects_missing_prompt_version_before_model_call(monkeypatch, stage, bad):
    from studypilot.errors import ParamError
    monkeypatch.setattr(notes, "LLMClient", forbidden)
    generation = video_generation(stage)
    generation["prompt_version"] = bad
    with pytest.raises(ParamError):
        video_generation(stage, generation)


@pytest.mark.parametrize("prepared,selected", [
    ("new", NAMES),
    ("transcribed", NAMES[1:]),
    ("plan", NAMES[2:]),
    ("described", NAMES[3:]),
    ("summarized", NAMES[3:]),
    ("partial", NAMES[3:]),
    ("complete", ()),
])
def test_formal_method_runtime_uses_only_missing_stages_with_local_models(env, prepared, selected):
    # Media units use the existing local fixture; runtime, loader, stages and SQLite are real.
    if prepared != "new":
        through(env, "transcribe_video" if prepared == "transcribed" else (
            "segment_video" if prepared == "plan" else "describe_video"))
    if prepared in ("summarized", "partial"):
        from studypilot.pipeline.video.orchestrate import _store_segment_summary
        rows = repo.list_topic_segments(env.conn, env.mid)
        for row in rows[:1] if prepared == "partial" else rows:
            _store_segment_summary(env.conn, env.mid, row["segment_index"],
                notes.SegmentSummary(row["topic"], "saved", ["saved fact"], prompt_version="old-summary-v1"))
    if prepared == "complete":
        through(env, "generate_video_notes")
    before = env.counts.copy()
    class LocalClient:
        db_path = env.db

        def call(self, stage, mid, task, progress):
            return env.service.execute(stage, mid, progress)

        def close(self):
            pass

    videos = VideoTools(env.db, client=LocalClient())
    responses = [json.dumps({"type": "tool", "name": "load_skill", "arguments": {"name": "video-notes"}}),
                 tool("load_tools", group="video-notes"), tool("list_materials")]
    if selected:
        responses += [tool("ask_user", question="Confirm the missing stages for this material?")]
    responses += [tool(name, material_id=env.mid) for name in selected]
    responses += [tool("get_note", material_id=env.mid), reply("Completed available notes")]
    selector = Model(*responses)
    task = TaskContext("t33-" + prepared, "Organize the supplied video", (env.mid,))
    runtime = AgentRuntime(task, default_registry(env.conn, video_tools=videos), CONFIG,
                           model=selector, on_event=TraceRecorder(env.conn, task.task_id))
    try:
        state = runtime.run(max_steps=4 if selected else 5)
        if selected:
            assert state.waiting.wait_for == "user"
            assert env.counts == before
            runtime.resume(task.task_id, state.waiting.wait_id, user_reply="Confirm these missing stages")
            runtime.update_task_context(replace(runtime.snapshot().task,
                authorization_scope=({"material_id": env.mid, "operations": selected},)))
            for stage in selected:
                state = runtime.step()
                assert state.status is RuntimeStatus.WAITING
                count = len(selector.calls)
                for _ in range(3):
                    assert runtime.step().status is RuntimeStatus.WAITING
                assert len(selector.calls) == count
                assert videos.wait(task.task_id, stage, env.mid, 15) and videos.resume(runtime)
            state = runtime.run(max_steps=2)
        assert state.status is RuntimeStatus.DONE
        assert state.history[-1].tool_name == "get_note" and state.history[-1].result.data["coverage_complete"]
        assert [row.tool_name for row in state.history if row.tool_name in NAMES] == list(selected)
        loaded = next(row for row in read_traces(env.conn, task.task_id) if row["tool_name"] == "load_skill")
        assert loaded["result"]["skill"] == {"name": "video-notes", "version": "v9"}
        if prepared != "new":
            assert env.counts["audio"] == before["audio"] and env.counts["asr"] == before["asr"]
        if prepared in ("described", "summarized", "partial", "complete"):
            assert env.counts["vlm"] == before["vlm"]
        if prepared in ("summarized", "complete"):
            assert env.counts["summary"] == before["summary"]
        if prepared == "partial":
            assert env.counts["summary"] == before["summary"] + 1
        if prepared == "complete":
            assert env.counts == before and not runtime.snapshot().task.authorization_scope
        assert all("parse_document" not in call["messages"][1]["content"] for call in selector.calls)
        assert "视频笔记操作方法" in selector.calls[1]["messages"][1]["content"]
        assert not any(row.tool_name == "load_tools" and row.arguments.get("group") == "knowledge"
                       for row in state.history)
        assert all("工具：search_notes\n" in call["messages"][1]["content"] for call in selector.calls)
        assert all(row.tool_name != "search_notes" for row in state.history)
    finally:
        videos.close()


def test_generation_without_usable_summary_does_not_claim_a_prompt_ran(env, monkeypatch):
    through(env, "describe_video")
    monkeypatch.setattr("studypilot.pipeline.stages.summarize_segment", lambda *a, **kw: None)
    monkeypatch.setattr(notes, "LLMClient", forbidden)
    result = env.service.execute("generate_video_notes", env.mid)
    assert not result.data["stage_complete"] and not result.data["final_note_ready"]
    rows = repo.list_notes(env.conn, env.mid)
    assert rows and all(row["text"] == "[本节未完成]" and row["prompt_version"] is row["skill_version"] is None for row in rows)


def test_main_agent_can_continue_to_knowledge_after_video_skill_finishes_organizing(tmp_path):
    from studypilot.mcp.client import MCPClient, VideoMCPClient
    from studypilot.storage.db import connect, init_schema
    from studypilot.tools.knowledge import KnowledgeTools
    from test_mcp_knowledge import parameters, evidence_reply
    db = tmp_path / "method-mcp.sqlite"
    conn = connect(db)
    init_schema(conn)
    video = tmp_path / "local.mp4"
    video.write_bytes(b"local fixture only")
    mid = repo.create_material(conn, kind="video", status="ready", duration_ms=2400000, local_path=str(video))
    videos = VideoTools(db, client=VideoMCPClient(db,
        servers={name: parameters(db, name) for name in ("materials", "notes")}))
    knowledge = KnowledgeTools(conn, client=MCPClient(db, domains=(),
        servers={name: parameters(db, name) for name in ("knowledge", "materials")}))

    def answer_original_question(messages):
        context = messages[1]["content"]
        user = json.loads(context.split("[用户上下文]\n", 1)[1].split("\n\n[", 1)[0])
        assert user["task"]["goal"] == task.goal
        assert user["message"] == "Confirm these four stages"
        assert "工具：search_notes\n" in context and "整理完成后继续回答原问题" in messages[0]["content"]
        return tool("search_notes", question="local final", material_id=mid)

    selector = Model(json.dumps({"type": "tool", "name": "load_skill", "arguments": {"name": "video-notes"}}),
        tool("load_tools", group="video-notes"), tool("list_materials"), tool("ask_user", question="Confirm missing stages?"),
        *(tool(stage, material_id=mid) for stage in NAMES), tool("get_note", material_id=mid),
        answer_original_question,
        tool("read_source", material_id=mid, start_ms=0, end_ms=1000),
        lambda messages: reply(evidence_reply(runtime.snapshot().history[-2].result)))
    task = TaskContext("t33-real-mcp-local-model", "Organize video notes, then explain local final facts and verify source", (mid,))
    runtime = AgentRuntime(task, default_registry(conn, video_tools=videos, knowledge_tools=knowledge), CONFIG,
        model=selector, on_event=TraceRecorder(conn, task.task_id))
    try:
        assert runtime.run(max_steps=4).waiting.wait_for == "user"
        assert not repo.list_topic_segments(conn, mid)
        state = runtime.snapshot()
        runtime.resume(task.task_id, state.waiting.wait_id, user_reply="Confirm these four stages")
        runtime.update_task_context(replace(runtime.snapshot().task,
            authorization_scope=({"material_id": mid, "operations": NAMES},)))
        for stage in NAMES:
            assert runtime.step().status is RuntimeStatus.WAITING
            assert videos.wait(task.task_id, stage, mid, 45) and videos.resume(runtime)
        organized = runtime.step()
        assert organized.history[-1].tool_name == "get_note"
        assert organized.history[-1].result.data["coverage_complete"]
        assert "search_notes" in runtime.registry
        assert "knowledge" not in SkillLoader().get("video-notes")["content"]
        state = runtime.run(max_steps=3)
        assert state.status is RuntimeStatus.DONE and "[材料" in state.answer and state.task.goal == task.goal
        traces = read_traces(conn, task.task_id)
        assert len(traces) == len(selector.calls) == 12
        assert not any(row.tool_name == "load_tools" and row.arguments.get("group") == "knowledge"
                       for row in state.history)
        assert traces[0]["result"]["skill"] == {"name": "video-notes", "version": "v9"}
        assert all(row["prompt_version"] == "video-merge-v1" and row["skill_version"] is None
                   for row in repo.list_notes(conn, mid))
        assert "视频笔记操作方法" in selector.calls[-1]["messages"][1]["content"]
        assert "parse_document" not in runtime.registry.names()
    finally:
        videos.close()
        knowledge.close()
        conn.close()
