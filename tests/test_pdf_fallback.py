"""Tests: synthetic PDFs, simulated cloud failures, real cache/SQLite."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest
import requests

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import ToolRegistry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import LlmConfig
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.pipeline.pdf import mineru, parser
from studypilot.pipeline.pdf.blocks import PdfBlock
from studypilot.pipeline.pdf.fallback import DEGRADED_WARNING, extract_text
from studypilot.pipeline.pdf.mineru import MinerUClient, cached_body_reader, read_cached_blocks
from studypilot.pipeline.pdf.parser import PdfParser, read_parse_state
from studypilot.storage import repository as repo
from studypilot.storage.ownership import material_ownership
from studypilot.tools.contract import TOOL_SPECS
from studypilot.tools.readers import ReadTools
from test_pdf_mineru import CONFIG, env
from test_runtime import Model, reply, tool


def pdf_bytes(*pages):
    """Tiny valid PDF with one Helvetica text stream per page, no authoring dependency."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        page_id, stream_id = len(objects) + 1, len(objects) + 2
        kids.append(f"{page_id} 0 R")
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                        f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_id} 0 R >>").encode())
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    output, offsets = bytearray(b"%PDF-1.4\n"), [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    output.extend(b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:]))
    output.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(output)


def fail_primary(error):
    def parse(*args):
        raise error
    return SimpleNamespace(parse=parse)


def degrade(env):
    env.source.write_bytes(pdf_bytes("Source page one", "Source page two"))
    env.queued.append(requests.Timeout("must not persist private signed URL"))
    return PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)


def test_local_backend_keeps_text_and_physical_pages_without_invented_structure(env):
    env.source.write_bytes(pdf_bytes("Neutral lesson one", "", "Neutral lesson three"))
    blocks = extract_text(env.source)
    assert blocks == [PdfBlock("Neutral lesson one", "text", 1), PdfBlock("", "text", 2),
                      PdfBlock("Neutral lesson three", "text", 3)]
    assert not env.calls


@pytest.mark.parametrize("data", [b"not a PDF", pdf_bytes("")])
def test_invalid_or_empty_pdf_is_not_success(env, data):
    env.source.write_bytes(data)
    with pytest.raises(DataError):
        extract_text(env.source)
    assert not (env.directory / "blocks.json").exists()


def test_normal_cloud_path_does_not_invoke_local_backend(env, monkeypatch):
    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("normal path must not fall back"))
    result = PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert result.is_ok and result.data["pdf_parse"] == {"backend": "mineru", "degraded": False, "warning": None}
    assert result.data["blocks"] == [asdict(b) for b in read_cached_blocks(env.db, env.mid)]
    assert len(env.calls) == 4


def test_ambiguous_submit_falls_back_once_and_preserves_job_and_warning_on_reopen(env, monkeypatch):
    result = degrade(env)
    assert result.outcome.value == "degraded" and result.reason == DEGRADED_WARNING
    assert [b["page"] for b in result.data["blocks"]] == [1, 2]
    cache = json.loads((env.directory / "blocks.json").read_text(encoding="utf-8"))
    assert cache["backend"] == "pdfplumber" and cache["warning"] == DEGRADED_WARNING
    assert cache["primary_error"] == {"kind": "网络类", "step": "pdf.http", "service": "MinerU"}
    assert "private" not in json.dumps(cache)
    job = (env.directory / "job.json").read_bytes()
    assert json.loads(job)["state"] == "creating"
    env.source.unlink()
    monkeypatch.setattr(mineru, "load_parser_config", lambda: pytest.fail("cache cannot load cloud config"))
    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("cache cannot re-extract PDF"))
    assert PdfParser().parse(env.db, env.mid).to_dict() == result.to_dict()
    assert len(env.calls) == 1 and (env.directory / "job.json").read_bytes() == job
    assert repo.get_material(env.conn, env.mid)["status"] == "ready"


@pytest.mark.parametrize("failure", [NetworkError("offline", step="pdf.http"), QuotaError("quota", step="pdf.api"),
    ParamError("HTTP 401"), ParamError("missing parser key", step="config.load"),
    DataError("malformed content list", step="pdf.map"), DataError("remote job failed", step="pdf.poll")])
def test_expected_primary_failures_use_same_block_contract(env, failure):
    env.source.write_bytes(pdf_bytes("Local body"))
    result = PdfParser(fail_primary(failure)).parse(env.db, env.mid)
    assert result.outcome.value == "degraded" and result.data["pdf_parse"]["degraded"] is True
    assert result.data["blocks"] == [asdict(PdfBlock("Local body", "text", 1))]


@pytest.mark.parametrize("step", ["pdf.cache", "pdf.resume", "pdf.parse", "pdf.config", "video.ownership"])
def test_local_state_or_ownership_errors_are_not_hidden_by_fallback(env, monkeypatch, step):
    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("must not hide local invariant failure"))
    error = DataError("local problem", step=step)
    with pytest.raises(DataError) as caught:
        PdfParser(fail_primary(error)).parse(env.db, env.mid)
    assert caught.value is error


def test_programming_or_disk_failure_does_not_trigger_fallback(env, monkeypatch):
    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("must not hide bug"))
    with pytest.raises(RuntimeError, match="bug"):
        PdfParser(fail_primary(RuntimeError("bug"))).parse(env.db, env.mid)


def test_cache_corruption_is_not_replaced_or_resubmitted(env):
    env.directory.mkdir(parents=True)
    path = env.directory / "blocks.json"
    path.write_text("broken", encoding="utf-8")
    with pytest.raises(DataError):
        PdfParser().parse(env.db, env.mid)
    assert path.read_text(encoding="utf-8") == "broken" and not env.calls


def test_failed_fallback_does_not_save_partial_blocks_or_duplicate_submit(env):
    env.source.write_bytes(b"damaged PDF")
    env.queued.append(requests.Timeout())
    with pytest.raises(DataError, match="pdfplumber"):
        PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert not (env.directory / "blocks.json").exists()
    with pytest.raises(DataError, match="pdfplumber"):
        PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert [c["method"] for c in env.calls] == ["POST"]


def test_atomic_cache_failure_preserves_existing_job_and_retry_stays_local(env, monkeypatch):
    env.source.write_bytes(pdf_bytes("Local body"))
    env.queued.append(requests.Timeout())
    replace = mineru.os.replace

    def fail_block_replace(source, target):
        if str(target).endswith("blocks.json"):
            raise OSError("disk failed")
        return replace(source, target)

    monkeypatch.setattr(mineru.os, "replace", fail_block_replace)
    with pytest.raises(OSError, match="disk failed"):
        PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert not (env.directory / "blocks.json").exists()
    assert {p.name for p in env.directory.iterdir()} == {"job.json"}
    monkeypatch.setattr(mineru.os, "replace", replace)
    assert PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid).outcome.value == "degraded"
    assert len(env.calls) == 1


def test_material_ownership_conflict_cannot_start_local_fallback(env, monkeypatch):
    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("locked material cannot fall back"))
    with material_ownership(env.db, env.mid), pytest.raises(ParamError, match="已有阶段"):
        PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert not env.calls


def test_concurrent_completed_cache_is_reused_before_local_parse(env, monkeypatch):
    expected = PdfBlock("Other caller finished", "text", 1)

    def concurrent_primary(*args):
        mineru._save(env.directory / "blocks.json", {"version": 1, "blocks": [asdict(expected)]})
        raise NetworkError("offline", step="pdf.http")

    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("already completed"))
    result = PdfParser(SimpleNamespace(parse=concurrent_primary)).parse(env.db, env.mid)
    assert result.is_ok and result.data["blocks"] == [asdict(expected)]


def test_budget_exhaustion_cannot_be_hidden_by_local_fallback(env, monkeypatch):
    monkeypatch.setattr(parser, "extract_text", lambda *_: pytest.fail("no fallback after budget exhaustion"))
    with pytest.raises(BudgetExceeded):
        PdfParser(fail_primary(BudgetExceeded("budget"))).parse(env.db, env.mid)
    with execution_budget(-1), pytest.raises(BudgetExceeded):
        PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert not env.calls


def test_budget_expired_after_local_extraction_does_not_publish_cache(env, monkeypatch):
    env.source.write_bytes(pdf_bytes("Local body"))
    calls = []

    def budget():
        calls.append(1)
        if len(calls) == 3:
            raise BudgetExceeded("exhausted before commit")

    monkeypatch.setattr(parser, "remaining_seconds", budget)
    with pytest.raises(BudgetExceeded):
        PdfParser(fail_primary(NetworkError("offline"))).parse(env.db, env.mid)
    assert not (env.directory / "blocks.json").exists()


def test_read_tools_show_durable_warning_in_material_note_source_and_trace(env):
    degrade(env)
    repo.add_note(env.conn, material_id=env.mid, section="Fixture note", text="Prepared note from fixture", page=1)
    env.conn.execute("UPDATE materials SET notes_merged_at=1 WHERE id=?", (env.mid,))
    env.conn.commit()
    reads = ReadTools(env.conn, pdf_body_reader=cached_body_reader(env.db))
    listed = reads.list_materials().data["materials"][0]
    assert listed["status"] == "ready" and listed["pdf_parse"]["warning"] == DEGRADED_WARNING
    source = reads.read_source(env.mid)
    assert source.outcome.value == "degraded" and DEGRADED_WARNING in source.reason
    assert source.data["text"] == "Source page one\n\nSource page two" and source.data["page"] is None
    page = reads.read_source(env.mid, page=1)
    assert page.data["text"] == "Source page one" and DEGRADED_WARNING in page.reason
    note = reads.get_note(env.mid)
    assert note.outcome.value == "degraded" and DEGRADED_WARNING in note.reason
    assert note.data["notes"][0]["text"] == "Prepared note from fixture"
    registry = ToolRegistry(s for s in TOOL_SPECS if s.name == "get_note")
    registry.bind("get_note", reads.get_note)
    runtime = AgentRuntime(TaskContext("t35-offline-trace", "Read prepared PDF note", (env.mid,)), registry,
                           LlmConfig("https://unused.invalid", "unused", "stub", "stub"),
                           model=Model(tool("get_note", material_id=env.mid), reply("Fixture completed")),
                           on_event=TraceRecorder(env.conn, "t35-offline-trace"))
    assert runtime.run(max_steps=3).status is RuntimeStatus.DONE
    traces = read_traces(env.conn, "t35-offline-trace")
    assert traces[0]["result"]["outcome"] == "degraded" and DEGRADED_WARNING in traces[0]["result"]["reason"]["text"]
    assert len(env.calls) == 1


def test_unmerged_note_keeps_warning_without_exposing_private_body(env):
    degrade(env)
    repo.add_note(env.conn, material_id=env.mid, section="Private", text="PRIVATE intermediate note", page=1)
    result = ReadTools(env.conn).get_note(env.mid)
    assert result.outcome.value == "incomplete" and result.data["notes"] == []
    assert result.data["pdf_parse"]["warning"] == DEGRADED_WARNING


@pytest.mark.parametrize("status,kind", [("deleted", "pdf"), ("received", "pdf"), ("ready", "video")])
def test_invalid_material_does_not_parse_or_fall_back(env, status, kind):
    env.conn.execute("UPDATE materials SET status=?, kind=? WHERE id=?", (status, kind, env.mid))
    env.conn.commit()
    with pytest.raises(ParamError):
        PdfParser(MinerUClient(CONFIG)).parse(env.db, env.mid)
    assert not env.calls


def test_existing_t34_cache_is_read_as_primary_without_rewrite(env):
    MinerUClient(CONFIG).parse(env.db, env.mid)
    path = env.directory / "blocks.json"
    before = path.read_bytes()
    assert PdfParser().parse(env.db, env.mid).is_ok
    assert read_parse_state(env.db, env.mid)["backend"] == "mineru"
    assert path.read_bytes() == before and len(env.calls) == 4
