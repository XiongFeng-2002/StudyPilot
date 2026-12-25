"""The small Chroma v2 HTTP surface used by VectorIndex, bounded by the task budget."""

from contextlib import contextmanager
import os
from pathlib import Path

import requests

from ..errors import DataError, NetworkError, ParamError
from ..net.budget import bounded_timeout, remaining_seconds


@contextmanager
def service_ownership(path):
    directory = Path(path).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".studypilot-service.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ParamError("同一Chroma目录已有服务运行，请连接已有服务，不要重复启动", step="chroma.start") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class ChromaCollection:
    def __init__(self, name, settings):
        host = f"[{settings.host}]" if ":" in settings.host else settings.host
        self.url = f"http://{host}:{settings.port}/api/v2/tenants/default_tenant/databases/default_database/collections"
        self.timeout, self.name = settings.request_timeout, name
        data = self._request("POST", "", {"name": name, "get_or_create": True,
                                          "configuration": {"hnsw": {"space": "cosine"}}})
        if not isinstance(data, dict) or not isinstance(data.get("id"), str):
            raise DataError("Chroma集合响应缺少ID", step="index.open")
        from uuid import UUID
        try:
            self.identity = str(UUID(data["id"]))
        except ValueError as exc:
            raise DataError("Chroma集合ID无效", step="index.open") from exc

    def _request(self, method, suffix, body=None):
        # The synchronous Chroma SDK uses timeout=None, including initial connection requests.
        # This narrow REST adapter bounds every operation without changing SDK private state.
        timeout = bounded_timeout(self.timeout)
        try:
            with requests.Session() as session:
                session.trust_env = False
                response = session.request(method, self.url + suffix, json=body,
                                           timeout=timeout, allow_redirects=False)
            remaining_seconds()
            if response.status_code >= 500:
                raise NetworkError("本地Chroma服务错误", step="index.http")
            if not 200 <= response.status_code < 300:
                raise DataError(f"本地Chroma返回HTTP {response.status_code}", step="index.http")
            return response.json() if response.content else None
        except requests.exceptions.JSONDecodeError as exc:
            raise DataError("本地Chroma返回无效JSON", step="index.http") from exc
        except requests.RequestException as exc:
            remaining_seconds()
            raise NetworkError("无法连接本地Chroma或请求超时，请检查Chroma服务", step="index.http") from exc
        except ValueError as exc:
            raise DataError("本地Chroma返回无效JSON", step="index.http") from exc

    def get(self, *, ids=None, where=None, include=None):
        return self._request("POST", f"/{self.identity}/get",
            {"ids": ids, "where": where, "include": include if include is not None else ["metadatas", "documents"]})

    def upsert(self, *, ids, documents, embeddings, metadatas):
        self._request("POST", f"/{self.identity}/upsert",
            dict(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas))

    def delete(self, *, ids=None, where=None):
        self._request("POST", f"/{self.identity}/delete", {"ids": ids, "where": where})

    def query(self, *, query_embeddings, n_results, where, include):
        return self._request("POST", f"/{self.identity}/query",
            dict(query_embeddings=query_embeddings, n_results=n_results, where=where, include=include))

    def count(self):
        return self._request("GET", f"/{self.identity}/count")
