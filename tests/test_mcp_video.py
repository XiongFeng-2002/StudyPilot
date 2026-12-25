"""Real stdio stage calls with local subprocess fixtures; no user media or paid service calls."""

import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.mcp.client import VideoMCPClient
from studypilot.mcp.materials import create_server as materials_server
from studypilot.mcp.notes import create_server as notes_server
from studypilot.storage.db import connect, init_schema
from studypilot.storage import repository as repo
from studypilot.storage.ownership import material_ownership
from studypilot.tools.video import NAMES, VideoTools
from studypilot.errors import ParamError


ROOT = Path(__file__).resolve().parents[1]


def parameters(db, domain):
    return StdioServerParameters(command=sys.executable,
        args=["-B", str(ROOT / "tests/mcp_video_server.py"), "--db", str(db), "--domain", domain],
        cwd=str(ROOT), env=dict(os.environ, PYTHONPATH=str(ROOT)))


def payload(result):
    return result.structured_content if result.structured_content is not None else json.loads(
        next(c.text for c in result.content if c.type == "text"))


@pytest.mark.parametrize("factory,names", [(materials_server, {"ping", *NAMES[:3], "read_source", "parse_document"}),
                                         (notes_server, {"ping", NAMES[3], "generate_paper_notes", "ensure_indexes"})])
def test_public_mcp_schema_only_has_material_id_and_no_legacy_tool(factory, names):
    exported = asyncio.run(factory().list_tools())
    assert {t.name for t in exported} == names
    for tool in exported:
        if tool.name in NAMES:
            assert set(tool.input_schema["properties"]) == {"material_id"}
            assert "工具：" in tool.description and "何时用：" in tool.description


def test_four_stages_through_real_mcp_connections_are_independent_and_reusable(tmp_path):
    db, video = tmp_path / "mcp.sqlite", tmp_path / "input.mp4"
    video.write_bytes(b"local media fixture")
    conn = connect(db)
    init_schema(conn)
    mid = repo.create_material(conn, kind="video", status="ready", local_path=str(video), duration_ms=2400000)
    client = VideoMCPClient(db, servers={name: parameters(db, name) for name in ("materials", "notes")})
    tools = VideoTools(db, client=client)
    context = TaskContext("mcp-flow", "stages only", (mid,), authorization_scope=({"material_id": mid, "operations": NAMES},))
    registry = default_registry(conn, video_tools=tools).for_task(context.task_id)
    assert registry.invoke("load_tools", {"group": "video-notes"}, task=context).is_ok
    try:
        for index, stage in enumerate(NAMES):
            started = time.monotonic()
            result = registry.invoke(stage, {"material_id": mid}, task=context)
            assert result.is_waiting and time.monotonic() - started < 1
            assert tools.wait(context.task_id, stage, mid, 45)
            result = tools.progress(context.task_id, stage, mid)
            assert result.is_ok, result.reason
            if index == 0:
                assert repo.list_topic_segments(conn, mid) == [] and repo.get_material(conn, mid)["transcribed_at"] is not None
            elif index == 1:
                assert repo.list_frame_groups(conn, mid) == []
            elif index == 2:
                assert repo.list_notes(conn, mid) == []
                assert all(row["described_at"] is not None for row in repo.list_topic_segments(conn, mid))
        events = [json.loads(line) for line in (tmp_path / "fixture-events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert Counter(events) == {"audio": 1, "asr": 2, "segment": 1, "frames": 2, "vlm": 2, "summary": 2, "merge": 1, "index": 1}
        assert repo.get_material(conn, mid)["status"] == "done"
        video.unlink()
        newer = TaskContext("mcp-reuse", "resume", (mid,), authorization_scope=context.authorization_scope)
        again = default_registry(conn, video_tools=tools).for_task(newer.task_id)
        again.invoke("load_tools", {"group": "video-notes"}, task=newer)
        for stage in NAMES:
            assert again.invoke(stage, {"material_id": mid}, task=newer).is_waiting
            assert tools.wait(newer.task_id, stage, mid, 10)
            assert tools.progress(newer.task_id, stage, mid).is_ok
        assert (tmp_path / "fixture-events.jsonl").read_text(encoding="utf-8").splitlines() == [json.dumps(x) for x in events]
    finally:
        tools.close()
        conn.close()


def test_actual_wire_calls_cannot_use_model_arguments_as_confirmation(tmp_path):
    db = tmp_path / "unauthorized.sqlite"

    async def scenario():
        async with stdio_client(parameters(db, "materials")) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                for meta in (None, {"studypilot": {"task_id": "task", "material_id": 2, "operations": list(NAMES)}},
                             {"studypilot": {"task_id": "task", "material_id": 1, "operations": [NAMES[3]]}}):
                    result = await session.call_tool(NAMES[0], {"material_id": 1}, meta=meta)
                    assert payload(result)["data"]["confirmation_required"]
                    assert not db.exists()
                approval = {"studypilot": {"task_id": "task", "material_id": 1, "operations": list(NAMES)}}
                result = await session.call_tool(NAMES[0], {"material_id": 1, "approved": True, "path": "untrusted"}, meta=approval)
                assert payload(result)["outcome"] == "incomplete" and not db.exists()
                for bad in (True, "1"):
                    result = await session.call_tool(NAMES[0], {"material_id": bad}, meta=approval)
                    assert result.is_error and not db.exists()

    asyncio.run(scenario())


def test_os_material_ownership_is_shared_across_processes_and_released_on_crash(tmp_path):
    db = tmp_path / "lock.sqlite"
    script = ("from studypilot.storage.ownership import material_ownership; import sys,os; "
              "c=material_ownership(sys.argv[1],1); c.__enter__(); print('locked',flush=True); sys.stdin.readline(); os._exit(23)")
    child = subprocess.Popen([sys.executable, "-B", "-c", script, str(db)], cwd=ROOT,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(ParamError):
            with material_ownership(db, 1):
                pytest.fail("another process must not acquire this material")
        with material_ownership(db, 2):
            pass
        child.communicate("exit\n", timeout=10)
        assert child.returncode == 23
        with material_ownership(db, 1):
            pass  # A leftover lock file is not a living owner.
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=10)
