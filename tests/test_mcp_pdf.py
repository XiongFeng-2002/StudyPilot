"""Real stdio transport and background stage reuse, with no external providers."""

import asyncio
import json

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.mcp.client import MCPClient, VideoMCPClient
from studypilot.mcp.materials import create_server
from studypilot.tools.video import VideoTools
from test_pdf_document import LLM, SCAN, Model as VisionModel, make_pdf, seed_blocks, stage, text
from studypilot.pipeline.pdf.blocks import PdfBlock
from test_pdf_mineru import env
from test_runtime import Model, reply, tool


def approval(mid):
    return {"studypilot": {"task_id": "t36-wire", "material_id": mid, "operations": ["parse_document"]}}


def test_pdf_public_schema_has_only_material_id():
    tools = asyncio.run(create_server().list_tools())
    schema = next(t for t in tools if t.name == "parse_document")
    assert set(schema.input_schema["properties"]) == {"material_id"}
    assert schema.input_schema["required"] == ["material_id"]
    assert all(label in schema.description for label in ("工具：", "用途：", "参数：", "边界：", "何时用："))


def test_real_stdio_cached_parse_requires_separate_approval_and_rejects_model_paths(env):
    env.source.write_bytes(make_pdf(text()))
    seed_blocks(env, PdfBlock("Saved native body", "text", 1))
    assert stage(env).execute("parse_document", env.mid).is_ok
    env.source.unlink()
    client = MCPClient(env.db, domains=("materials",))
    try:
        denied = client.request("materials", "parse_document", {"material_id": env.mid}, short=False)
        assert denied.data["confirmation_required"]
        invalid = client.request("materials", "parse_document", {"material_id": env.mid, "path": "untrusted"},
                                 meta=approval(env.mid), short=False)
        assert invalid.outcome.value == "incomplete" and "只接受 material_id" in invalid.reason
        result = client.request("materials", "parse_document", {"material_id": env.mid}, meta=approval(env.mid), short=False)
        assert result.is_ok and result.data["stage_complete"] and result.data["blocks"][0]["text"] == "Saved native body"
        public = json.dumps(result.to_dict())
        assert "api_key" not in public and LLM.api_key not in public and str(env.source) not in public
    finally:
        client.close()
    assert not env.calls


def test_real_stdio_scan_returns_structured_error_before_provider_config(env):
    env.source.write_bytes(make_pdf(SCAN))
    client = MCPClient(env.db, domains=("materials",))
    try:
        result = client.request("materials", "parse_document", {"material_id": env.mid}, meta=approval(env.mid), short=False)
        assert result.outcome.value == "incomplete" and "疑似扫描页/纯位图页" in result.reason
        assert result.data["stage_complete"] is False
    finally:
        client.close()


def test_paper_tools_load_on_demand_then_use_existing_background_wait_and_resume(env):
    env.source.write_bytes(make_pdf(text()))
    seed_blocks(env, PdfBlock("Already parsed source", "text", 1))
    assert stage(env).execute("parse_document", env.mid).is_ok
    client = VideoMCPClient(env.db)
    tools = VideoTools(env.db, client=client)
    context = TaskContext("t36-background", "只解析PDF，不生成笔记", (env.mid,),
                          authorization_scope=({"material_id": env.mid, "operations": ("parse_document",)},))
    registry = default_registry(env.conn, video_tools=tools)
    assert "parse_document" not in registry.describe_all()
    model = Model(tool("load_tools", group="paper-notes"), tool("parse_document", material_id=env.mid), reply("PDF解析阶段完成，尚未生成笔记"))
    runtime = AgentRuntime(context, registry, LLM, model=model, on_event=TraceRecorder(env.conn, context.task_id))
    try:
        state = runtime.run(max_steps=2)
        assert state.status is RuntimeStatus.WAITING and len(model.calls) == 2
        assert "parse_document" in runtime.registry.names() and "transcribe_video" not in runtime.registry.names()
        assert tools.wait(context.task_id, "parse_document", env.mid, 45)
        assert tools.resume(runtime) and not tools.resume(runtime)
        assert runtime.step().status is RuntimeStatus.DONE
        assert len(model.calls) == 3 and len(read_traces(env.conn, context.task_id)) == 3
        assert runtime.snapshot().history[1].result.data["stage_complete"] is True
    finally:
        tools.close()
