"""Cloud v4 local-file parsing, durable task/result reuse, and disk-only body reads."""

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from urllib.parse import quote, urlsplit
from zipfile import BadZipFile, ZipFile

import requests

from ...config import load_parser_config
from ...errors import DataError, NetworkError, ParamError, QuotaError, classify_http
from ...net.budget import bounded_timeout
from ...net.retry import call_with_retry
from ...storage import repository as repo
from ...storage.db import connect
from ...storage.ownership import material_ownership
from .blocks import PdfBlock, map_content_list


class _Rejected(DataError):
    """The API explicitly rejected the request, unlike an ambiguous transport failure."""


def _directory(db_path, material_id):
    if str(db_path) == ":memory:" or type(material_id) is not int or material_id < 1:
        raise ParamError("PDF 缓存需要文件数据库和有效材料 ID", step="pdf.cache")
    db = Path(db_path).resolve()
    return db.parent / "processing" / db.name / "pdf" / str(material_id)


def _json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("object required")
        return data
    except (ValueError, UnicodeError) as exc:
        raise DataError("PDF 缓存 JSON 损坏，保留现场，不自动重新提交", step="pdf.cache") from exc


def _save_bytes(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            staged = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _save(path, value):
    _save_bytes(path, json.dumps(value, ensure_ascii=False).encode("utf-8"))


def read_cached_blocks(db_path, material_id):
    path = _directory(db_path, material_id) / "blocks.json"
    if not path.is_file():
        return None
    data = _json(path)
    try:
        if data["version"] != 1 or not isinstance(data["blocks"], list):
            raise ValueError("unsupported cache")
        return [PdfBlock(**item) for item in data["blocks"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError("PDF 块缓存结构无效", step="pdf.cache") from exc


def cached_body_reader(db_path):
    def read(material):
        blocks = read_cached_blocks(db_path, material["id"]) if material["kind"] == "pdf" else None
        return "\n\n".join(b.text for b in blocks or [] if b.text.strip())
    return read


class MinerUClient:
    def __init__(self, config=None, *, timeout=30.0, wait_timeout=300.0, poll_interval=2.0):
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (timeout, wait_timeout, poll_interval)):
            raise ParamError("PDF 请求/等待超时与轮询间隔须为有限正数", step="pdf.config")
        self.config = config
        self.timeout, self.wait_timeout, self.poll_interval = timeout, wait_timeout, poll_interval

    def _remaining(self, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise NetworkError("MinerU 等待超时，已保存任务可继续查询，不重新提交", step="pdf.poll", service="MinerU")
        return min(self.timeout, bounded_timeout(left))

    def _request(self, method, url, deadline, *, headers=None, **kwargs):
        parsed = urlsplit(url) if isinstance(url, str) else None
        if parsed is None or parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise DataError("MinerU 返回的服务地址无效", step="pdf.http", service="MinerU")
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.request(method, url, headers=headers or {}, timeout=self._remaining(deadline),
                                           allow_redirects=False, **kwargs)
            if not 200 <= response.status_code < 300:
                raise classify_http(response.status_code)
            return response
        except requests.RequestException as exc:
            raise NetworkError("MinerU 请求连接失败或超时", step="pdf.http", service="MinerU") from exc

    def _api(self, method, suffix, deadline, **kwargs):
        response = self._request(method, self.config.base_url.rstrip("/") + suffix, deadline,
                                 headers={"Authorization": "Bearer " + self.config.api_key}, **kwargs)
        try:
            payload = response.json()
            if type(payload["code"]) is not int:
                raise ValueError("code")
            if payload["code"] != 0:
                code = payload["code"]
                error = QuotaError if code in (-60018, -60019) else _Rejected
                raise error(f"MinerU 接口错误码 {code}", step="pdf.api", service="MinerU")
            if not isinstance(payload["data"], dict):
                raise ValueError("data")
            return payload["data"]
        except (ValueError, KeyError, TypeError) as exc:
            raise DataError("MinerU 响应缺少有效 code/data", step="pdf.api", service="MinerU") from exc

    def parse(self, db_path, material_id):
        _directory(db_path, material_id)
        with material_ownership(db_path, material_id):
            return self._parse_owned(db_path, material_id)

    def _parse_owned(self, db_path, material_id):
        """Internal entry for a stage already holding material ownership."""
        directory = _directory(db_path, material_id)
        conn = connect(db_path)
        try:
            material = repo.get_material(conn, material_id)
        finally:
            conn.close()
        if not material or material["kind"] != "pdf" or material["status"] not in ("ready", "processing", "failed", "done"):
            raise ParamError("材料不是可处理的 PDF", step="pdf.parse")
        cached = read_cached_blocks(db_path, material_id)
        if cached is not None:
            return cached
        self.config = self.config or load_parser_config()
        source = Path(material["local_path"] or "")
        if not source.is_file() or not 0 < source.stat().st_size <= 200 * 1024 * 1024:
            raise ParamError("PDF 原文件不可用或超过 200MB", step="pdf.parse")
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        job_path = directory / "job.json"
        job = _json(job_path) if job_path.is_file() else None
        deadline = time.monotonic() + self.wait_timeout
        if job is None or job.get("state") == "rejected":
            self._remaining(deadline)
            job = {"sha256": digest, "base_url": self.config.base_url, "state": "creating"}
            _save(job_path, job)  # Durable intent prevents a second POST after an ambiguous failure/crash.
            try:
                data = self._api("POST", "/file-urls/batch", deadline,
                                 json={"files": [{"name": source.name}], "model_version": "vlm",
                                       "enable_formula": True, "enable_table": True})
            except (ParamError, QuotaError, _Rejected) as exc:
                job.update(state="rejected", error=str(exc))
                _save(job_path, job)
                raise  # A later explicit invocation may retry a confirmed rejection, never this call.
            if isinstance(data.get("batch_id"), str) and data["batch_id"]:
                job.update(batch_id=data["batch_id"], state="created")
                _save(job_path, job)
            if (not job.get("batch_id") or not isinstance(data.get("file_urls"), list) or len(data["file_urls"]) != 1
                    or not isinstance(data["file_urls"][0], str)):
                raise DataError("MinerU 提交响应缺少任务编号或单文件上传地址", step="pdf.submit")
            job["upload_url"] = data["file_urls"][0]
            _save(job_path, job)
        if job.get("sha256") != digest or job.get("base_url") != self.config.base_url:
            raise DataError("PDF 文件或解析服务已变化，不能复用旧任务", step="pdf.resume")
        if not job.get("batch_id"):
            raise DataError("上次提交结果不确定，请核实服务端任务；不会自动重复提交", step="pdf.submit")
        if job["state"] == "created":
            if not job.get("upload_url"):
                raise DataError("已有任务缺少上传地址，保留编号待核对，不重新提交", step="pdf.submit")
            job["state"] = "uploading"
            _save(job_path, job)
            with source.open("rb") as handle:
                self._request("PUT", job["upload_url"], deadline, data=handle)
            job["state"] = "uploaded"
            _save(job_path, job)
        archive = directory / "result.zip"
        if not archive.is_file():
            self._retrieve(job, archive, deadline)
        try:
            with ZipFile(archive) as zipped:
                names = [n for n in zipped.namelist() if Path(n).name.endswith("_content_list.json") or Path(n).name == "content_list.json"]
                if len(names) != 1:
                    raise DataError("MinerU ZIP 未包含唯一 content_list，保留原包待核对", step="pdf.map")
                blocks = map_content_list(json.loads(zipped.read(names[0])))
        except (BadZipFile, ValueError, UnicodeError) as exc:
            raise DataError("MinerU ZIP 或内容 JSON 无效，保留现场", step="pdf.map") from exc
        if not blocks:
            raise DataError("MinerU 没有返回任何内容块", step="pdf.map")
        _save(directory / "blocks.json", {"version": 1, "blocks": [asdict(b) for b in blocks]})
        return blocks

    def _retrieve(self, job, archive, deadline):
        suffix = "/extract-results/batch/" + quote(job["batch_id"], safe="")
        while True:
            data = call_with_retry(lambda: self._api("GET", suffix, deadline), attempts=3)
            results = data.get("extract_result")
            if not isinstance(results, list) or len(results) != 1 or not isinstance(results[0], dict):
                raise DataError("MinerU 查询缺少单文件状态", step="pdf.poll")
            result = results[0]
            state = result.get("state")
            if state in ("done", "failed"):
                job["result"] = result
                _save(archive.parent / "job.json", job)
            if state == "done":
                response = call_with_retry(lambda: self._request("GET", result.get("full_zip_url"), deadline), attempts=3)
                _save_bytes(archive, response.content)
                return
            if state == "failed":
                raise DataError("MinerU 解析任务失败，已保留任务编号供核查", step="pdf.poll", service="MinerU")
            if state not in ("waiting-file", "pending", "running", "converting"):
                raise DataError("MinerU 返回未知任务状态", step="pdf.poll")
            if state == "waiting-file" and job["state"] == "uploading":
                raise DataError("上次上传结果不确定，先核实上传；不会自动重新上传或提交", step="pdf.resume")
            time.sleep(min(self.poll_interval, self._remaining(deadline)))
