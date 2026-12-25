"""Tests with synthetic vendor responses and real SQLite/cache/MCP; no paid parsing."""

from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import requests

from studypilot.config import ParserConfig
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.mcp.client import MCPClient
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.pipeline.pdf import mineru
from studypilot.pipeline.pdf.blocks import PdfBlock, map_content_list
from studypilot.pipeline.pdf.mineru import MinerUClient, cached_body_reader, read_cached_blocks
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.storage.ownership import material_ownership
from studypilot.tools.readers import ReadTools


CONFIG = ParserConfig("https://parser.invalid/api/v4", "parser-key-never-to-cdn")
UPLOAD = "https://upload.invalid/file?signed=private-upload"
DOWNLOAD = "https://cdn.invalid/result.zip?signed=private-result"
CONTENT = [
    {"type": "text", "text_level": 1, "text": "A neutral paper", "page_idx": 0, "bbox": [0, 0, 1000, 50]},
    {"type": "text", "text": "Left column, lower paragraph", "page_idx": 0, "bbox": [0, 500, 400, 900]},
    {"type": "text", "text": "Right column, upper paragraph", "page_idx": 0, "bbox": [500, 50, 900, 100]},
    {"type": "equation", "text": "$$\\frac{a}{b}$$", "text_format": "latex", "page_idx": 1},
    {"type": "table", "table_caption": ["Table 1"], "table_body": "<table><tr><td>A &amp; B</td></tr></table>",
     "table_footnote": ["Measured values"], "page_idx": 1},
    {"type": "image", "image_caption": ["Figure caption"], "img_path": "images/figure.png", "page_idx": 1},
]


def zipped(content=CONTENT, name="paper_content_list.json", extra=None):
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        archive.writestr(name, json.dumps(content))
        archive.writestr("full.md", "NOT the canonical body")
        archive.writestr("images/figure.png", b"figure asset")
        for path, data in (extra or {}).items():
            archive.writestr(path, data)
    return output.getvalue()


def response(data=None, *, status=200, content=None):
    result = requests.Response()
    result.status_code = status
    result._content = content if content is not None else json.dumps({"code": 0, "data": data or {}}).encode()
    return result


def task(state="done", **kwargs):
    return response({"extract_result": [{"state": state, "full_zip_url": DOWNLOAD, **kwargs}]})


@pytest.fixture
def env(tmp_path, monkeypatch):
    db, source = tmp_path / "source.sqlite", tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.7 synthetic request fixture, not a rendered PDF")
    conn = connect(db)
    init_schema(conn)
    mid = repo.create_material(conn, kind="pdf", status="ready", local_path=str(source))
    calls, queued = [], []

    def request(session, method, url, **kwargs):
        saved = dict(kwargs)
        if "data" in saved:
            saved["data"] = saved["data"].read()
        calls.append({"method": method, "url": url, **saved})
        assert session.trust_env is False and kwargs["allow_redirects"] is False
        assert 0 < kwargs["timeout"] <= 30
        if queued:
            item = queued.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if method == "POST":
            return response({"batch_id": "batch-1", "file_urls": [UPLOAD]})
        if method == "PUT":
            return response()
        if "extract-results" in url:
            return task()
        assert url == DOWNLOAD
        return response(content=zipped())

    monkeypatch.setattr(requests.Session, "request", request)
    result = SimpleNamespace(db=db, source=source, conn=conn, mid=mid, calls=calls, queued=queued,
                             directory=mineru._directory(db, mid))
    yield result
    conn.close()


def test_mapping_uses_vendor_reading_order_and_own_contract():
    blocks = map_content_list(CONTENT)
    assert [b.text for b in blocks[:3]] == [i["text"] for i in CONTENT[:3]]
    assert blocks[0] == PdfBlock("A neutral paper", "heading", 1, (0, 0, 1000, 50))
    assert blocks[3].type == "formula" and blocks[3].text == CONTENT[3]["text"] and blocks[3].page == 2
    assert blocks[4].text == "Table 1\n" + CONTENT[4]["table_body"] + "\nMeasured values"
    assert blocks[5].type == "figure" and blocks[5].text == "Figure caption"
    assert all(set(asdict(b)) == {"text", "type", "page", "bbox"} for b in blocks)


@pytest.mark.parametrize("item,expected", [({}, ("", "unknown", None)),
    ({"type": "future", "text": "kept", "vendor_field": 1}, ("kept", "unknown", None)),
    ({"type": [], "text": None, "page_idx": True}, ("", "unknown", None)),
    ({"type": "text", "page_idx": -1}, ("", "text", None)),
    ({"type": "text", "page_idx": "1", "text_level": "1"}, ("", "text", None)),
    ({"type": "list", "list_items": ["one", None, "two"]}, ("one\ntwo", "list", None)),
    ({"type": "code", "code_body": "x = 1"}, ("x = 1", "code", None)),
    ({"type": "table", "table_caption": "Caption"}, ("Caption", "table", None)),
    ({"type": "chart", "chart_caption": ["Trend"]}, ("Trend", "figure", None)),
    ({"type": "page_footnote", "text": "Footnote", "page_idx": 0}, ("Footnote", "footnote", 1))])
def test_missing_unknown_fields_do_not_crash_or_invent_page(item, expected):
    block = map_content_list([item])[0]
    assert (block.text, block.type, block.page) == expected


@pytest.mark.parametrize("bbox", [[], "0,0,1,1", [0, 1, 2], [0, 0, float("inf"), 10],
                                  [10, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 1001, 1], [False, 0, 1, 1]])
def test_invalid_optional_bbox_does_not_lose_text(bbox):
    assert map_content_list([{"text": "kept", "bbox": bbox}])[0] == PdfBlock("kept", "unknown", None)


@pytest.mark.parametrize("value", [{}, None, [[{"type": "text"}]], ["not a block"]])
def test_non_v1_output_is_explicitly_rejected(value):
    with pytest.raises(DataError):
        map_content_list(value)


def test_submit_upload_poll_download_persist_then_read_without_provider(env, monkeypatch):
    blocks = MinerUClient(CONFIG).parse(env.db, env.mid)
    assert blocks == read_cached_blocks(env.db, env.mid)
    assert [c["method"] for c in env.calls] == ["POST", "PUT", "GET", "GET"]
    assert env.calls[0]["json"] == {"files": [{"name": "paper.pdf"}], "model_version": "vlm",
                                    "enable_formula": True, "enable_table": True}
    assert env.calls[1]["data"] == env.source.read_bytes()
    for call in env.calls:
        assert call["headers"] == ({"Authorization": "Bearer " + CONFIG.api_key} if "parser.invalid" in call["url"] else {})
    with ZipFile(env.directory / "result.zip") as archive:
        assert json.loads(archive.read("paper_content_list.json")) == CONTENT
        assert archive.read("images/figure.png") == b"figure asset"
    assert len(env.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()) > 0
    assert repo.get_material(env.conn, env.mid)["status"] == "ready"  # Stage status is owned by DocumentStage.
    env.source.unlink()
    monkeypatch.setattr(mineru, "load_parser_config", lambda: pytest.fail("cached read must not require credentials"))
    assert MinerUClient().parse(env.db, env.mid) == blocks
    for _ in range(2):
        result = ReadTools(env.conn, pdf_body_reader=cached_body_reader(env.db)).read_source(env.mid)
        assert result.outcome.value == "degraded" and result.data["source_scope"] == "body_preview"
        assert "Left column" in result.data["text"] and "NOT the canonical body" not in result.data["text"]
        assert result.data["page"] is None
    assert len(env.calls) == 4
    assert "逐页正文缓存" in ReadTools(env.conn, pdf_body_reader=cached_body_reader(env.db)).read_source(env.mid, page=1).reason


def test_missing_cache_is_unavailable_not_note_or_external_parse(env):
    repo.add_note(env.conn, material_id=env.mid, section="Only a summary", text="NOT source text", page=1)
    result = ReadTools(env.conn, pdf_body_reader=cached_body_reader(env.db)).read_source(env.mid)
    assert result.outcome.value == "incomplete" and "text" not in result.data and not env.calls


def test_real_materials_mcp_reads_saved_pdf_body_without_parser_config(env):
    MinerUClient(CONFIG).parse(env.db, env.mid)
    client = MCPClient(env.db, domains=("materials",))
    try:
        result = client.request("materials", "read_source", {"material_id": env.mid})
    finally:
        client.close()
    assert result.data["source_scope"] == "body_preview" and "Left column" in result.data["text"]
    assert len(env.calls) == 4


def test_ambiguous_submit_does_not_retry_or_resubmit_after_reopen(env):
    env.queued.append(requests.Timeout("signed secret must not appear"))
    with pytest.raises(NetworkError, match="MinerU 请求") as caught:
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert "secret" not in str(caught.value)
    with pytest.raises(DataError, match="提交结果不确定"):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert [c["method"] for c in env.calls] == ["POST"]


@pytest.mark.parametrize("error,expected", [(response(status=503), NetworkError), (response(status=429), QuotaError),
    (response(status=401), ParamError), (response(content=b'{"code":-60018}'), QuotaError),
    (response(content=b'{"code":-60002}'), DataError), (response(content=b"broken"), DataError),
    (response(content=b'{"code":false,"data":{}}'), DataError), (response({"file_urls": [UPLOAD]}), DataError)])
def test_submission_errors_never_multiply_requests(env, error, expected):
    env.queued.append(error)
    with pytest.raises(expected):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 1


@pytest.mark.parametrize("rejection", [response(status=401), response(status=429), response(content=b'{"code":-60002}')])
def test_confirmed_rejection_can_be_retried_by_a_later_explicit_invocation(env, rejection):
    env.queued.append(rejection)
    with pytest.raises((ParamError, QuotaError, DataError)):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 1 and mineru._json(env.directory / "job.json")["state"] == "rejected"
    assert MinerUClient(CONFIG).parse(env.db, env.mid) == map_content_list(CONTENT)
    assert len(env.calls) == 5


def test_known_batch_id_is_preserved_even_when_upload_url_is_missing(env):
    env.queued.append(response({"batch_id": "known-batch"}))
    for _ in range(2):
        with pytest.raises(DataError):
            MinerUClient(CONFIG).parse(env.db, env.mid)
    assert mineru._json(env.directory / "job.json")["batch_id"] == "known-batch" and len(env.calls) == 1


def test_upload_timeout_can_resume_by_querying_completed_original_task(env):
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), requests.Timeout()])
    with pytest.raises(NetworkError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert mineru._json(env.directory / "job.json")["state"] == "uploading"
    assert MinerUClient(CONFIG).parse(env.db, env.mid) == map_content_list(CONTENT)
    assert [c["method"] for c in env.calls] == ["POST", "PUT", "GET", "GET"]


def test_uncertain_upload_waiting_file_stops_without_reupload(env):
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), requests.Timeout(), task("waiting-file")])
    with pytest.raises(NetworkError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    with pytest.raises(DataError, match="上传结果不确定"):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert [c["method"] for c in env.calls] == ["POST", "PUT", "GET"]


def test_poll_retries_only_get_then_reopen_reuses_job(env, monkeypatch):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda seconds: None)
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), response(),
                       response(status=503), response(status=503), response(status=503)])
    with pytest.raises(NetworkError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert [c["method"] for c in env.calls] == ["POST", "PUT", "GET", "GET", "GET"]
    assert MinerUClient(CONFIG).parse(env.db, env.mid) == map_content_list(CONTENT)
    assert [c["method"] for c in env.calls].count("POST") == 1
    assert [c["method"] for c in env.calls].count("PUT") == 1


@pytest.mark.parametrize("state", ["failed", "unknown", None])
def test_terminal_or_unknown_remote_state_stops_no_resubmit(env, state):
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), response(), task(state)])
    with pytest.raises(DataError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 3 and not (env.directory / "blocks.json").exists()


def test_wait_deadline_is_bounded_and_resume_does_not_submit(env, monkeypatch):
    clock = SimpleNamespace(now=0.)
    def sleep(seconds):
        clock.now += seconds
    monkeypatch.setattr(mineru, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), response(), task("pending"), task("running")])
    with pytest.raises(NetworkError, match="等待超时"):
        MinerUClient(CONFIG, wait_timeout=2, poll_interval=1).parse(env.db, env.mid)
    assert clock.now == 2 and len(env.calls) == 4
    assert MinerUClient(CONFIG).parse(env.db, env.mid) == map_content_list(CONTENT)
    assert sum(c["method"] == "POST" for c in env.calls) == 1


def test_final_cache_write_failure_keeps_zip_for_zero_request_resume(env, monkeypatch):
    save = mineru._save
    def fail_blocks(path, value):
        if path.name == "blocks.json":
            raise OSError("simulated disk write failure")
        save(path, value)
    monkeypatch.setattr(mineru, "_save", fail_blocks)
    with pytest.raises(OSError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert (env.directory / "result.zip").is_file() and len(env.calls) == 4
    monkeypatch.setattr(mineru, "_save", save)
    assert MinerUClient(CONFIG).parse(env.db, env.mid) == map_content_list(CONTENT) and len(env.calls) == 4


@pytest.mark.parametrize("archive", [b"broken zip", zipped([], name="layout.json"), zipped([]),
    zipped({}, name="paper_content_list.json"), zipped(CONTENT, extra={"other_content_list.json": "[]"})])
def test_invalid_download_is_preserved_not_replaced_or_resubmitted(env, archive):
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), response(), task(), response(content=archive)])
    for _ in range(2):
        with pytest.raises(DataError):
            MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 4 and (env.directory / "result.zip").read_bytes() == archive


def test_original_archive_members_are_never_extracted_as_paths(env):
    archive = zipped(extra={"../../outside.txt": "must stay inside zip"})
    env.queued.extend([response({"batch_id": "batch-1", "file_urls": [UPLOAD]}), response(), task(), response(content=archive)])
    MinerUClient(CONFIG).parse(env.db, env.mid)
    assert not (env.directory.parent.parent / "outside.txt").exists()
    assert sorted(p.name for p in env.directory.iterdir()) == ["blocks.json", "job.json", "result.zip"]


def test_same_material_lock_and_changed_source_are_respected(env, monkeypatch):
    with material_ownership(env.db, env.mid):
        with pytest.raises(ParamError, match="已有阶段"):
            MinerUClient(CONFIG).parse(env.db, env.mid)
    env.queued.append(requests.Timeout())
    with pytest.raises(NetworkError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    env.source.write_bytes(b"changed PDF content")
    with pytest.raises(DataError, match="文件或解析服务已变化"):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 1


@pytest.mark.parametrize("name,value", [("timeout", 0), ("wait_timeout", float("inf")), ("poll_interval", True)])
def test_bad_timing_options_rejected(name, value):
    with pytest.raises(ParamError):
        MinerUClient(CONFIG, **{name: value})


def test_bad_material_and_budget_do_not_send_requests(env):
    with pytest.raises(ParamError):
        MinerUClient(CONFIG).parse(env.db, True)
    with pytest.raises(ParamError):
        MinerUClient(CONFIG).parse(env.db, 999)
    with execution_budget(-1):
        with pytest.raises(BudgetExceeded):
            MinerUClient(CONFIG).parse(env.db, env.mid)
    assert not env.calls
    assert not (env.directory / "job.json").exists()


def test_cache_is_scoped_to_database_not_only_material_id(env, tmp_path):
    MinerUClient(CONFIG).parse(env.db, env.mid)
    assert read_cached_blocks(tmp_path / "other.sqlite", env.mid) is None


@pytest.mark.parametrize("data", ["not json", "[]", '{"version":2,"blocks":[]}',
    '{"version":1,"blocks":[{"text":3,"type":"text","page":1}]}'])
def test_corrupt_cache_fails_without_network_or_note_substitution(env, data):
    env.directory.mkdir(parents=True)
    (env.directory / "blocks.json").write_text(data, encoding="utf-8")
    with pytest.raises(DataError):
        cached_body_reader(env.db)(repo.get_material(env.conn, env.mid))
    assert not env.calls


@pytest.mark.parametrize("url", ["http://upload.invalid/file", "https://user:secret@upload.invalid/file", None])
def test_invalid_presigned_url_is_not_followed_or_given_credentials(env, url):
    env.queued.append(response({"batch_id": "batch-1", "file_urls": [url]}))
    with pytest.raises(DataError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 1


def test_redirect_is_not_followed_and_never_retried_as_a_submit(env):
    env.queued.append(response(status=302))
    with pytest.raises(DataError):
        MinerUClient(CONFIG).parse(env.db, env.mid)
    assert len(env.calls) == 1


def test_failed_atomic_replace_preserves_previous_value_and_removes_temp(env, monkeypatch):
    path = env.db.parent / "atomic.json"
    mineru._save(path, {"state": "old"})
    before = {p.name for p in path.parent.iterdir()}
    def fail_replace(*args):
        raise OSError("simulated replace error")
    monkeypatch.setattr(mineru.os, "replace", fail_replace)
    with pytest.raises(OSError):
        mineru._save(path, {"state": "new"})
    assert mineru._json(path) == {"state": "old"} and {p.name for p in path.parent.iterdir()} == before
