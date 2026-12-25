"""Production call sites through real SDK serialization and an in-memory HTTP transport."""
from dataclasses import replace
import json
from types import SimpleNamespace

import httpx2
import openai
import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.config import LlmConfig
from studypilot.llm import LLMClient
from studypilot.pipeline import notes
from studypilot.pipeline.video import describe, segment
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult


@pytest.fixture
def wire(monkeypatch):
    state = {"content": "", "requests": []}
    clients = []
    factory = openai.OpenAI

    def handle(request):
        assert request.url.path == "/v1/chat/completions"
        state["requests"].append(json.loads(request.content))
        return httpx2.Response(200, json={"id": "local", "created": 0, "model": "text-stub",
            "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": state["content"]}}]})

    def build(**kwargs):
        client = factory(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handle), trust_env=False))
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "OpenAI", build)
    try:
        yield state
    finally:
        for client in clients:
            client.close()


def exercise(role, cfg, wire, monkeypatch):
    if role == "agent":
        wire["content"] = '{"type":"reply","text":"Local response"}'
        runtime = AgentRuntime(TaskContext("thinking-wire", "Say hello"), default_registry(), cfg)
        assert runtime.step().status is RuntimeStatus.DONE
    elif role == "segment":
        wire["content"] = '[{"start_seg_index":0,"end_seg_index":0,"topic":"Lesson"}]'
        assert segment._segment_with_retry([{"text": "Saved fact", "start_ms": 0, "end_ms": 1000}], cfg)
    elif role == "summary":
        wire["content"] = '{"topic":"Lesson","summary":"Saved fact","points":["Saved fact"]}'
        assert notes.summarize_segment("Saved fact", [], cfg) is not None
    elif role == "vlm":
        monkeypatch.setattr(describe, "_to_data_uri", lambda path: "data:image/png;base64,dGVzdA==")
        wire["content"] = "A local image description"
        assert describe._call_vlm(LLMClient(cfg), cfg, [{"image_path": "unused.png"}]) == wire["content"]
    else:
        conn = connect(":memory:")
        init_schema(conn)
        try:
            mid = repo.create_material(conn, kind="video", title="Lesson", duration_ms=1000)
            repo.add_topic_segments(conn, mid, [(0, 0, 1000, "Lesson")])
            with conn:
                conn.execute("UPDATE topic_segments SET summary_json=? WHERE material_id=?",
                    ('{"topic":"Lesson","summary":"Saved fact","points":["Saved fact"]}', mid))
            if role == "merge":
                wire["content"] = '[{"section":"Lesson","items":[{"text":"Saved fact","seg_index":0}]}]'
                assert notes.merge_notes(conn, mid, [segment.TopicSegment(0, 1000, "Lesson")], cfg).note_count == 1
        finally:
            conn.close()
    assert len(wire["requests"]) == 1


@pytest.mark.parametrize("role", ["agent", "segment", "summary", "merge", "vlm"])
@pytest.mark.parametrize("thinking", [False, True, None])
def test_production_calls_use_gateway_thinking_policy(wire, monkeypatch, role, thinking):
    cfg = LlmConfig("https://unused.invalid/v1", "stub", "text-stub", "vlm-stub", enable_thinking=thinking)
    exercise(role, cfg, wire, monkeypatch)
    body = wire["requests"][0]
    assert ("enable_thinking" in body) == (thinking is not None)
    assert body.get("enable_thinking") is thinking
    assert "extra_body" not in body and "temperature" not in body


@pytest.mark.parametrize("role", ["summary"])
@pytest.mark.parametrize("global_value,override", [(False, True), (True, False), (None, False)])
def test_capability_override_reaches_serialized_request(wire, monkeypatch, role, global_value, override):
    cfg = LlmConfig("https://unused.invalid/v1", "stub", "text-stub", "vlm-stub", enable_thinking=global_value)
    cfg = replace(cfg, **{role + "_enable_thinking": override})
    exercise(role, cfg, wire, monkeypatch)
    assert wire["requests"][0]["enable_thinking"] is override
