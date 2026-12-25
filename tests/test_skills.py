"""Tests: file format, progressive context, runtime selection and traces."""

import json
from pathlib import Path
import os
import subprocess
import sys
import tomllib
import zipfile

import pytest
import yaml

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.prompt import build_agent_input
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, format_replay, read_traces
from studypilot.config import ContextConfig, LlmConfig
from studypilot.errors import DataError, ParamError
from studypilot.skills.loader import LOAD_SKILL_SPEC, REQUIRED_FIELDS, SkillLoader, parse_skill
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult


def _fields(name="video-test"):
    return {"name": name, "description": "Test method: " + name,
            "version": "v1", "output_contract": {"required": ["notes"]},
            "verify": ["has_location"]}


def _document(data=None, body="METHOD_BODY"):
    return "---\n" + yaml.safe_dump(_fields() if data is None else data, allow_unicode=True) + "---\n" + body + "\n"


def _section(context, name):
    return json.loads(context.split(f"[{name}]\n", 1)[1].split("\n\n[", 1)[0])


@pytest.fixture
def catalog(tmp_path):
    documents = {}
    for name in ("video-test", "paper-test"):
        documents[name] = _document(_fields(name), body=name.upper() + "_METHOD_" + "x" * 6000 + "_END")
        (tmp_path / (name + ".md")).write_text(documents[name], encoding="utf-8")
    return SkillLoader(tmp_path), documents


def test_yaml_and_full_markdown_are_preserved_without_executing_contracts():
    data = _fields()
    data["description"] = "Description with colon: method\nand another line"
    data["verify"] = ["a future check", {"configuration": "not executed by tests"}]
    text = _document(data)
    parsed = parse_skill(text)
    assert {key: parsed[key] for key in data} == data
    assert parsed["content"] == text


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_missing_frontmatter_fields_are_rejected(field):
    data = _fields()
    del data[field]
    with pytest.raises(DataError, match="缺少"):
        parse_skill(_document(data))


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_null_frontmatter_fields_are_rejected(field):
    data = {**_fields(), field: None}
    with pytest.raises(DataError, match="缺少"):
        parse_skill(_document(data))


@pytest.mark.parametrize("field", ["name", "description", "version"])
@pytest.mark.parametrize("value", [" ", 1, ["text"]])
def test_metadata_and_version_are_explicit_nonempty_text(field, value):
    with pytest.raises(DataError, match="非空文本"):
        parse_skill(_document({**_fields(), field: value}))


@pytest.mark.parametrize("text", ["no header", "---\nname: x", "---\n[broken\n---\nbody",
                                 "---\n- list\n---\nbody", _document(body=" "),
                                 _document({**_fields(), "name": "../video"})])
def test_invalid_envelope_and_names_are_rejected(text):
    with pytest.raises(DataError):
        parse_skill(text)


def test_yaml_cannot_construct_python_objects(monkeypatch):
    monkeypatch.setattr(os, "system", lambda *args: pytest.fail("YAML must not execute commands"))
    with pytest.raises(DataError):
        parse_skill("---\n!!python/object/apply:os.system ['anything']\n---\nbody")


def test_duplicate_skill_names_and_missing_directory_are_explicit_errors(tmp_path):
    for filename in ("one.md", "two.md"):
        (tmp_path / filename).write_text(_document(), encoding="utf-8")
    with pytest.raises(DataError, match="重复"):
        SkillLoader(tmp_path)
    with pytest.raises(DataError, match="无法读取"):
        SkillLoader(tmp_path / "missing")


def test_metadata_auto_injection_only_exposes_name_and_description(catalog):
    loader, documents = catalog
    registry = default_registry(skill_loader=loader)
    context = build_agent_input("question", registry).messages[1]["content"]
    assert _section(context, "Skill 元数据") == list(loader.metadata())
    assert all(set(item) == {"name", "description"} for item in loader.metadata())
    assert "_METHOD_" not in context and "output_contract" not in context
    assert "已加载 Skill" not in context and "load_skill" in context
    assert set(loader.get("video-test")) == {*_fields(), "content"}
    assert documents["video-test"] not in context


def test_named_load_returns_exact_content_and_versions_without_paths(catalog):
    loader, documents = catalog
    registry = default_registry(skill_loader=loader)
    result = registry.invoke("load_skill", {"name": "video-test"})
    assert result.is_ok
    assert result.data == {"name": "video-test", "version": "v1", "content": documents["video-test"]}
    assert "path" not in result.data
    assert all(label in LOAD_SKILL_SPEC.render() for label in ("工具：", "用途：", "参数：", "边界：", "何时用："))


@pytest.mark.parametrize("name", [None, True, 1, [], {}, "../.env", ".env", "unknown"])
def test_unknown_or_path_like_names_do_not_read_arbitrary_files(catalog, monkeypatch, name):
    loader, _ = catalog
    registry = default_registry(skill_loader=loader)
    monkeypatch.setattr(Path, "read_text", lambda *a, **kw: pytest.fail("No arbitrary file reads"))
    result = registry.invoke("load_skill", {"name": name})
    assert result.outcome.value == "incomplete" and "未定义" in result.reason


def test_catalog_snapshot_and_returned_values_are_isolated(catalog, tmp_path):
    loader, documents = catalog
    loader.metadata()[0]["name"] = "changed"
    loader.get("video-test")["output_contract"]["required"].append("mutated")
    (tmp_path / "video-test.md").write_text(_document({**_fields(), "version": "v2"}), encoding="utf-8")
    assert loader.get("video-test")["version"] == "v1"
    assert loader.get("video-test")["output_contract"] == {"required": ["notes"]}
    assert loader.load_skill("video-test").data["content"] == documents["video-test"]
    assert SkillLoader(tmp_path).get("video-test")["version"] == "v2"


def test_empty_catalog_is_valid_and_has_explicit_unknown_load(tmp_path):
    (tmp_path / "ignored.txt").write_text("not a skill", encoding="utf-8")
    registry = default_registry(skill_loader=SkillLoader(tmp_path))
    assert registry.skill_metadata == ()
    assert not registry.invoke("load_skill", {"name": "video-test"}).is_ok


def test_loaded_method_survives_zero_history_and_failed_load_cannot_replace_it(catalog):
    loader, documents = catalog
    registry = default_registry(skill_loader=loader)
    result = registry.invoke("load_skill", {"name": "video-test"})
    history = [ToolObservation(1, "load_skill", result),
               ToolObservation(2, "load_skill", ToolResult.incomplete("failed", {"name": "video-test", "version": "v2"}))]
    context = render_context("next", registry, history=history, config=ContextConfig(0, 0))
    assert _section(context, "工具历史") == []
    assert _section(context, "已加载 Skill") == [result.data]
    assert "PAPER-TEST_METHOD_" not in context
    assert _section(context, "已加载 Skill")[0]["content"] == documents["video-test"]
    second = {**result.data, "version": "v2", "content": "explicitly loaded replacement"}
    history.append(ToolObservation(3, "load_skill", ToolResult.ok(second)))
    assert _section(render_context("next", registry, history=history), "已加载 Skill") == [second]


@pytest.mark.parametrize("kind", ["video", "paper"])
def test_stub_agent_selects_loads_waits_and_retains_full_versioned_method(catalog, kind):
    loader, documents = catalog
    conn = connect(":memory:")
    init_schema(conn)
    task_id = "skill-" + kind
    selected = kind + "-test"
    other = "paper-test" if kind == "video" else "video-test"
    calls = []

    class SelectingStub:
        def invoke(self, messages, **kwargs):
            context = messages[1]["content"]
            calls.append(messages)
            if len(calls) == 1:
                assert "_METHOD_" not in context
                metadata = _section(context, "Skill 元数据")
                choice = next(item for item in metadata if kind in item["description"])
                return json.dumps({"type": "tool", "name": "load_skill", "arguments": {"name": choice["name"]}})
            assert _section(context, "已加载 Skill") == [
                {"name": selected, "version": "v1", "content": documents[selected]}]
            assert other.upper() + "_METHOD_" not in context
            if len(calls) == 2:
                return json.dumps({"type": "tool", "name": "ask_user", "arguments": {"question": "Continue?"}})
            return json.dumps({"type": "reply", "text": "Method loaded."})

    try:
        registry = default_registry(conn, skill_loader=loader)
        runtime = AgentRuntime(TaskContext(task_id, "Use the " + kind + " method"), registry,
                               LlmConfig("http://test.local", "stub", "text", "vlm"), model=SelectingStub(),
                               context_config=ContextConfig(0, 0), on_event=TraceRecorder(conn, task_id))
        waiting = runtime.run(max_steps=2)
        assert waiting.status is RuntimeStatus.WAITING and len(calls) == 2
        row = read_traces(conn, task_id)[0]
        assert row["result"]["data"]["truncated"]
        assert row["result"]["skill"] == {"name": selected, "version": "v1"}
        assert '"version": "v1"' in format_replay([row])
        runtime.resume(task_id, waiting.waiting.wait_id, user_reply="continue")
        assert runtime.run(max_steps=1).status is RuntimeStatus.DONE and len(calls) == 3
        assert len(read_traces(conn, task_id)) == 3
        assert registry.skill_metadata == loader.metadata()
    finally:
        conn.close()


def test_packaged_markdown_discovery_works_from_zip(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert "*.md" in config["tool"]["setuptools"]["package-data"]["studypilot.skills"]
    archive = tmp_path / "skills.zip"
    with zipfile.ZipFile(archive, "w") as out:
        for suffix in ("*.py", "*.json"):
            for source in (root / "studypilot").rglob(suffix):
                out.write(source, source.relative_to(root).as_posix())
        out.writestr("studypilot/skills/video-test.md", _document())
    child = subprocess.run(
        [sys.executable, "-B", "-c", "from studypilot.skills.loader import SkillLoader; "
         "s=SkillLoader(); print(s.load_skill('video-test').data['version'])"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(archive)}, text=True, capture_output=True, timeout=30)
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "v1"


def test_operational_skill_needs_name_description_and_project_version():
    fields = {key: _fields()[key] for key in ("name", "description", "version")}
    text = _document(fields, body="Load the declared tools and inspect existing products before acting.")
    parsed = parse_skill(text)
    assert REQUIRED_FIELDS == ("name", "description", "version")
    assert parsed == {**fields, "content": text}
    assert "output_contract" not in parsed and "verify" not in parsed


@pytest.mark.parametrize("extra", [{"output_contract": {"type": "object"}}, {"verify": ["future-check"]},
                                   {"output_contract": None, "verify": None},
                                   {"output_contract": "not a schema", "verify": "not executable"}])
def test_generation_declarations_are_optional_and_inert_for_loader(extra, tmp_path):
    fields = {key: _fields()[key] for key in REQUIRED_FIELDS}
    text = _document({**fields, **extra})
    (tmp_path / "method.md").write_text(text, encoding="utf-8")
    loader = SkillLoader(tmp_path)
    assert loader.get(fields["name"]) == {**fields, **extra, "content": text}
    assert loader.load_skill(fields["name"]).data == {"name": fields["name"], "version": "v1", "content": text}
    assert all(set(row) == {"name", "description"} for row in loader.metadata())


@pytest.mark.parametrize("kind,group", [("video", "video-notes"), ("paper", "knowledge")])
def test_description_routed_method_guides_loading_without_business_or_authority(tmp_path, kind, group):
    from studypilot.tools.video import NAMES

    documents = {}
    for selected_kind, selected_group in (("video", "video-notes"), ("paper", "knowledge")):
        fields = {"name": selected_kind + "-operation", "description": "Operational " + selected_kind + " fixture",
                  "version": "operation-v1"}
        documents[fields["name"]] = _document(fields, body="Load tools: " + selected_group + ". Confirm before processing.")
        (tmp_path / (fields["name"] + ".md")).write_text(documents[fields["name"]], encoding="utf-8")
    conn = connect(":memory:")
    init_schema(conn)
    business_calls, inputs = [], []
    selected = kind + "-operation"
    registry = default_registry(conn, skill_loader=SkillLoader(tmp_path))
    for name in (*NAMES, "search_notes"):
        registry.bind(name, lambda **arguments: business_calls.append(arguments) or ToolResult.ok())

    class SelectingModel:
        def invoke(self, messages, **kwargs):
            context = messages[1]["content"]
            inputs.append(context)
            if len(inputs) == 1:
                assert "已加载 Skill" not in context and "Load tools:" not in context
                choice = next(item for item in _section(context, "Skill 元数据") if kind in item["description"])
                return json.dumps({"type": "tool", "name": "load_skill", "arguments": {"name": choice["name"]}})
            assert _section(context, "已加载 Skill") == [{"name": selected, "version": "operation-v1", "content": documents[selected]}]
            assert _section(context, "用户上下文")["task"]["authorization_scope"] == []
            assert not business_calls
            if len(inputs) == 2:
                return json.dumps({"type": "tool", "name": "load_tools", "arguments": {"group": group}})
            if len(inputs) == 3:
                return json.dumps({"type": "tool", "name": "ask_user", "arguments": {"question": "Confirm processing?"}})
            return json.dumps({"type": "reply", "text": "Method and tools loaded; no business execution."})

    task_id = "description-route-" + kind
    try:
        runtime = AgentRuntime(TaskContext(task_id, "Use the " + kind + " method"), registry,
            LlmConfig("http://unused.invalid", "stub", "text", "vlm"), model=SelectingModel(),
            context_config=ContextConfig(0, 0), on_event=TraceRecorder(conn, task_id))
        state = runtime.run(max_steps=3)
        assert state.status is RuntimeStatus.WAITING and not state.task.authorization_scope and not business_calls
        assert runtime.registry.invoke("load_tools", {"group": group}, task=state.task).data["already_loaded"]
        runtime.resume(task_id, state.waiting.wait_id, user_reply="Continue")
        assert runtime.step().status is RuntimeStatus.DONE and len(inputs) == 4 and not business_calls
        rows = read_traces(conn, task_id)
        assert len(rows) == 4 and rows[0]["result"]["skill"] == {"name": selected, "version": "operation-v1"}
        assert rows[2]["event"] == "resume"
    finally:
        conn.close()


@pytest.mark.parametrize("legacy", [None, "outdated routing", ["unused"], {"unused": True}])
def test_old_applies_when_is_preserved_only_as_raw_markdown_not_discovery(legacy, tmp_path):
    fields = {key: _fields()[key] for key in REQUIRED_FIELDS}
    text = _document({**fields, "applies_when": legacy})
    (tmp_path / "legacy.md").write_text(text, encoding="utf-8")
    loader = SkillLoader(tmp_path)
    assert loader.get(fields["name"]) == {**fields, "content": text}
    registry = default_registry(skill_loader=loader)
    context = build_agent_input("video task", registry).messages[1]["content"]
    assert _section(context, "Skill 元数据") == [{"name": fields["name"], "description": fields["description"]}]
    assert "applies_when" not in context
    assert loader.load_skill(fields["name"]).data["content"] == text


def test_parallel_use_and_not_use_sections_load_intact_without_becoming_discovery_fields(tmp_path):
    fields = {"name": "video-method", "description": "Create notes from a video; not for reading existing notes.", "version": "fixture-v3"}
    body = "## When to use\nCreate or resume video notes.\n\n## When not to use\nRead existing notes.\n\n## Workflow\nLoad declared tools."
    text = _document(fields, body)
    (tmp_path / "method.md").write_text(text, encoding="utf-8")
    loader = SkillLoader(tmp_path)
    registry = default_registry(skill_loader=loader)
    before = build_agent_input("Create notes", registry).messages[1]["content"]
    assert "When to use" not in before and "When not to use" not in before
    result = registry.invoke("load_skill", {"name": fields["name"]})
    history = [ToolObservation(1, "load_skill", result)]
    after = render_context("continue", registry, history=history, config=ContextConfig(0, 0))
    assert _section(after, "已加载 Skill") == [{"name": fields["name"], "version": "fixture-v3", "content": text}]
    assert _section(after, "工具历史") == []
