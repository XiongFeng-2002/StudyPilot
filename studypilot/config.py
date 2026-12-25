"""配置读取：全部来自 .env，不硬编码。

关键配置与 key 都写在仓库根目录的 .env 里（模板见 .env.example）。
本模块只做三件事：把 .env 读进环境变量、定义配置类、按能力分组加载并校验。

配置项按"能力"命名、不含服务商：模型服务（文本 / VLM）、知识库（向量 / rerank）、
语音转写、文档解析。服务商与模型 id 都只是 .env 里的值——换供应商、换模型只改 .env，
不动一行代码。

凭据按能力分组加载，这本身就是凭据隔离的实现方式：
    主流程          load_llm_config() + load_asr_config()
    knowledge-mcp   load_kb_config()
    materials-mcp   load_parser_config()
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Mapping

from dotenv import load_dotenv

from .errors import ParamError

load_dotenv()  # 把 .env 读进 os.environ（不覆盖已存在的环境变量）；没有 .env 就什么都不做

# 协议常量，不是配置：不传 verbose_json 只回纯文本、拿不到段级时间戳；
# 改了它 ASR 链路会静默坏掉，所以留在代码里、不进 .env。
ASR_RESPONSE_FORMAT = "verbose_json"

# 能力名（错误提示用），不写服务商名——供应商可换
_SVC_LLM = "模型服务"
_SVC_KB = "知识库"
_SVC_ASR = "语音转写"
_SVC_PARSER = "文档解析"


@dataclass(frozen=True)
class LlmConfig:
    """模型服务：文本与 VLM 共用一套 base_url 与 api key。"""

    base_url: str
    api_key: str
    text_model: str
    vlm_model: str
    summary_enable_thinking: bool | None = None
    enable_thinking: bool | None = False

    def __post_init__(self) -> None:
        for name in ("summary_enable_thinking", "enable_thinking"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ParamError(f"LLM_{name.upper()} 必须是布尔值或未配置", step="config.load", service=_SVC_LLM)


@dataclass(frozen=True)
class KbConfig:
    """知识库：向量化与 rerank 共用一套 base_url 与 api key（独立于模型服务）。"""

    base_url: str
    api_key: str
    embedding_model: str
    rerank_model: str


@dataclass(frozen=True)
class IndexConfig:
    path: str = "var/chroma"
    batch_size: int = 32
    timeout: float = 60.0
    host: str = "127.0.0.1"
    port: int = 8000
    request_timeout: float = 10.0

    def __post_init__(self):
        if (not isinstance(self.path, str) or not self.path.strip()
                or type(self.batch_size) is not int or not 1 <= self.batch_size <= 256
                or type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0):
            raise ParamError("索引配置需要非空目录、1–256 的批量大小和正数超时", step="config.index")
        if (self.host not in ("127.0.0.1", "localhost", "::1") or type(self.port) is not int
                or not 1 <= self.port <= 65535 or type(self.request_timeout) not in (int, float)
                or not math.isfinite(self.request_timeout) or self.request_timeout <= 0):
            raise ParamError("Chroma 仅连接本机，端口须为1–65535，HTTP超时须为正数", step="config.index")


def load_index_config(env: Mapping[str, str] | None = None) -> IndexConfig:
    e = _env(env)
    try:
        return IndexConfig(str(e.get("KB_CHROMA_PATH", "var/chroma")).strip(),
                           int(e.get("KB_EMBEDDING_BATCH_SIZE", "32")),
                           float(e.get("KB_EMBEDDING_TIMEOUT", "60")),
                           str(e.get("KB_CHROMA_HOST", "127.0.0.1")).strip(),
                           int(e.get("KB_CHROMA_PORT", "8000")),
                           float(e.get("KB_CHROMA_TIMEOUT", "10")))
    except (ValueError, TypeError) as exc:
        raise ParamError("知识库索引配置格式错误，请检查 .env", step="config.index") from exc


@dataclass(frozen=True)
class RetrievalConfig:
    candidates: int = 20
    timeout: float = 10.0
    attempts: int = 2

    def __post_init__(self):
        if (type(self.candidates) is not int or not 1 <= self.candidates <= 200 or
                type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or self.timeout <= 0 or
                type(self.attempts) is not int or not 1 <= self.attempts <= 2):
            raise ParamError("检索配置须为 1–200 个候选、正数超时、1–2 次尝试", step="config.retrieval")


def load_retrieval_config(env: Mapping[str, str] | None = None) -> RetrievalConfig:
    e = _env(env)
    try:
        return RetrievalConfig(int(e.get("KB_RETRIEVAL_CANDIDATES", "20")),
                               float(e.get("KB_RETRIEVAL_TIMEOUT", "10")),
                               int(e.get("KB_RETRIEVAL_ATTEMPTS", "2")))
    except (ValueError, TypeError) as exc:
        raise ParamError("知识库检索配置格式错误，请检查 .env", step="config.retrieval") from exc


@dataclass(frozen=True)
class AsrConfig:
    base_url: str
    api_key: str
    model: str
    response_format: str


@dataclass(frozen=True)
class ParserConfig:
    """文档解析服务。"""

    base_url: str
    api_key: str


@dataclass(frozen=True)
class ContextConfig:
    history_turns: int = 6
    result_max_chars: int = 2000

    def __post_init__(self) -> None:
        for name in ("history_turns", "result_max_chars"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ParamError(f"上下文配置 {name} 必须是非负整数", step="context.config")


def load_context_config(env: Mapping[str, str] | None = None) -> ContextConfig:
    e = _env(env)
    values = {}
    for name, key, default in (("history_turns", "AGENT_HISTORY_TURNS", 6),
                               ("result_max_chars", "AGENT_RESULT_MAX_CHARS", 2000)):
        try:
            values[name] = int(str(e.get(key, default)))
        except (TypeError, ValueError) as exc:
            raise ParamError(f"{key} 必须是非负整数，请检查 .env", step="context.config") from exc
        if values[name] < 0:
            raise ParamError(f"{key} 必须是非负整数，请检查 .env", step="context.config")
    return ContextConfig(**values)


def _env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def _read(env: Mapping[str, str], name: str, what: str, *, service: str) -> str:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        raise ParamError(
            f"{service} 缺少 {what}：请在 .env 里填写 {name}（参考 .env.example）",
            step="config.load",
            service=service,
        )
    return str(raw).strip()


def _url(value: str, name: str, *, service: str) -> str:
    if not value.startswith(("http://", "https://")):
        raise ParamError(
            f"{name} 不是合法 URL：{value!r}",
            step="config.load",
            service=service,
        )
    return value


def load_llm_config(env: Mapping[str, str] | None = None) -> LlmConfig:
    e = _env(env)
    return LlmConfig(
        base_url=_url(_read(e, "LLM_BASE_URL", "base_url", service=_SVC_LLM), "LLM_BASE_URL", service=_SVC_LLM),
        api_key=_read(e, "LLM_API_KEY", "api key", service=_SVC_LLM),
        text_model=_read(e, "LLM_TEXT_MODEL", "model id", service=_SVC_LLM),
        vlm_model=_read(e, "LLM_VLM_MODEL", "model id", service=_SVC_LLM),
        summary_enable_thinking=_optional_bool(e, "LLM_SUMMARY_ENABLE_THINKING"),
        enable_thinking=_optional_bool(e, "LLM_ENABLE_THINKING") if "LLM_ENABLE_THINKING" in e else False,
    )


def _optional_bool(env: Mapping[str, str], name: str) -> bool | None:
    raw = env.get(name)
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip().lower()
    if value not in ("true", "false"):
        raise ParamError(f"{name} 必须是 true、false 或留空，请检查 .env", step="config.load", service=_SVC_LLM)
    return value == "true"


def load_kb_config(env: Mapping[str, str] | None = None) -> KbConfig:
    e = _env(env)
    return KbConfig(
        base_url=_url(_read(e, "KB_BASE_URL", "base_url", service=_SVC_KB), "KB_BASE_URL", service=_SVC_KB),
        api_key=_read(e, "KB_API_KEY", "api key", service=_SVC_KB),
        embedding_model=_read(e, "KB_EMBEDDING_MODEL", "model id", service=_SVC_KB),
        rerank_model=_read(e, "KB_RERANK_MODEL", "model id", service=_SVC_KB),
    )


def load_asr_config(env: Mapping[str, str] | None = None) -> AsrConfig:
    e = _env(env)
    return AsrConfig(
        base_url=_url(_read(e, "ASR_BASE_URL", "base_url", service=_SVC_ASR), "ASR_BASE_URL", service=_SVC_ASR),
        api_key=_read(e, "ASR_API_KEY", "api key", service=_SVC_ASR),
        model=_read(e, "ASR_MODEL", "model id", service=_SVC_ASR),
        response_format=ASR_RESPONSE_FORMAT,
    )


def load_parser_config(env: Mapping[str, str] | None = None) -> ParserConfig:
    e = _env(env)
    return ParserConfig(
        base_url=_url(_read(e, "PARSER_BASE_URL", "base_url", service=_SVC_PARSER), "PARSER_BASE_URL", service=_SVC_PARSER),
        api_key=_read(e, "PARSER_API_KEY", "api key", service=_SVC_PARSER),
    )


def mask_key(key: str) -> str:
    """给日志和终端看的打码形式，不泄漏中间部分。"""
    if len(key) <= 8:
        return "***"
    return f"{key[:3]}…{key[-4:]}"
