"""An owned local Chroma server for real-index tests, with no paid model calls."""
import os
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import sys
import time

import pytest
import requests

from studypilot.config import IndexConfig


@contextmanager
def running_chroma(settings, log_path):
    port = settings.port
    env = dict(os.environ, KB_CHROMA_PATH=settings.path, KB_CHROMA_HOST=settings.host,
               KB_CHROMA_PORT=str(port), ANONYMIZED_TELEMETRY="False")
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "studypilot", "chroma"],
            cwd=Path(__file__).resolve().parents[1], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 30
            with requests.Session() as session:
                session.trust_env = False
                while True:
                    if process.poll() is not None:
                        pytest.fail("Local Chroma exited: " + log_path.read_text("utf-8"))
                    try:
                        response = session.get(f"http://127.0.0.1:{port}/api/v2/heartbeat", timeout=.5)
                        if response.ok and isinstance(response.json().get("nanosecond heartbeat"), int):
                            break
                    except (requests.RequestException, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        pytest.fail("Local Chroma startup timed out: " + log_path.read_text("utf-8"))
                    time.sleep(.05)
            yield settings
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


@pytest.fixture(scope="session")
def chroma_server(tmp_path_factory):
    directory = tmp_path_factory.mktemp("chroma-service")
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    with running_chroma(IndexConfig(str(directory / "data"), port=port), directory / "server.log") as settings:
        yield settings
