"""命令行入口：启动检查与配置查看。

    python -m studypilot            # 检查配置与外部依赖
    python -m studypilot config     # 只看配置（key 打码）
    python -m studypilot trace <task_id> [--db <path>]  # 只读回放
    python -m studypilot chroma     # 启动统一的本地向量库服务，Ctrl+C停止
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys

from . import preflight
from .agent.trace import format_replay, read_traces
from .config import AsrConfig, KbConfig, LlmConfig, load_asr_config, load_index_config, load_kb_config, load_llm_config, mask_key
from .errors import DataError, ParamError, error_summary
from .logging_setup import get_logger, setup
from .storage.db import DEFAULT_DB_PATH, connect

log = get_logger("cli")


def _print_config(llm: LlmConfig, kb: KbConfig, asr: AsrConfig) -> None:
    print("== 配置检查 ==")
    print(f"  模型服务 base_url : {llm.base_url}")
    print(f"  模型服务 api key  : {mask_key(llm.api_key)}")
    print(f"  文本模型      : {llm.text_model}")
    print(f"  VLM 模型      : {llm.vlm_model}")
    print(f"  知识库 base_url  : {kb.base_url}")
    print(f"  知识库 api key   : {mask_key(kb.api_key)}")
    print(f"  向量模型      : {kb.embedding_model}")
    print(f"  rerank 模型   : {kb.rerank_model}")
    print(f"  ASR base_url  : {asr.base_url}")
    print(f"  ASR key       : {mask_key(asr.api_key)}")
    print(f"  ASR 模型      : {asr.model}（response_format={asr.response_format}）")
    print("  注：文档解析服务的 key 归 materials-mcp 进程，这里不读（凭据隔离）")


def _load_main_config() -> tuple[LlmConfig, KbConfig, AsrConfig]:
    return load_llm_config(), load_kb_config(), load_asr_config()


def _trace(task_id: str | None, path: str | None) -> int:
    if not task_id:
        print("用法：python -m studypilot trace <任务 id> [--db <数据库路径>]")
        return 2
    conn = None
    try:
        target = Path(path) if path is not None else DEFAULT_DB_PATH
        conn = sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        print(format_replay(read_traces(conn, task_id)))
        return 0
    except (sqlite3.Error, DataError, OSError) as exc:
        print(error_summary(exc, step="agent.trace"))
        return 1
    finally:
        if conn is not None:
            conn.close()


def _chroma() -> int:
    try:
        settings = load_index_config()
    except ParamError as exc:
        print(error_summary(exc))
        return 2
    from chromadb.cli.cli import app
    from .kb.chroma import service_ownership
    previous = sys.argv
    try:
        sys.argv = ["chroma", "run", "--path", settings.path, "--host", settings.host, "--port", str(settings.port)]
        with service_ownership(settings.path):
            app()
    except ParamError as exc:
        print(error_summary(exc))
        return 1
    finally:
        sys.argv = previous
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="studypilot", description="StudyPilot 启动检查")
    parser.add_argument(
        "command",
        nargs="?",
        default="check",
        choices=("check", "config", "trace", "chroma"),
        help="check（默认）：配置 + 外部依赖；config：只看配置；trace：回放任务轨迹；chroma：启动本地向量库",
    )
    parser.add_argument("target", nargs="?", default=None, help="trace 的任务 id")
    parser.add_argument("--db", help="trace 使用的数据库路径")
    args = parser.parse_args(argv)
    setup()

    if args.command == "trace":
        return _trace(args.target, args.db)
    if args.db is not None:
        parser.error("--db 仅用于 trace 回放")
    if args.command == "chroma":
        if args.target is not None:
            parser.error("chroma 不接受材料ID；目录、地址和端口从配置读取")
        return _chroma()
    try:
        llm, kb, asr = _load_main_config()
    except ParamError as err:
        summary = error_summary(err)
        log.error(summary)
        print(summary)
        print("\n配置没读通，先把它修好再跑。")
        return 2

    _print_config(llm, kb, asr)
    if args.command == "config":
        return 0

    print("\n== 外部依赖检查 ==")
    problems = preflight.check_tools()
    if problems:
        print(preflight.format_problems(problems))
        for p in problems:
            log.error(error_summary(ParamError(p.detail, step="preflight", service=p.what)))
        return 1

    print("  ffmpeg / ffprobe 就绪")
    print("\n一切就绪。")
    return 0
