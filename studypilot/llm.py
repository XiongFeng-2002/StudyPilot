"""通用模型网关。

本模块是"跟模型 API 对话"这一层，只负责三件事：
  1. 建客户端：api_key / base_url / timeout / max_retries=0，全部来自 LlmConfig（.env），
     不出现任何服务商名；
  2. 发请求：invoke（非流式，返回整段文本）、invoke_stream（流式，逐段 yield 文本）、
     request（任意 OpenAI 兼容端点的通用 POST，返回原始 JSON dict）；
  3. 归错误：把 openai SDK 的异常统一归到 errors.py 的四类（网络 / 参数 / 限额 / 数据），
     供调用点（net.retry.call_with_retry）决定"重试 / 降级 / 留痕"。

不做什么：
  · 不做业务语义——embed / rerank 的"结果长什么样、怎么解析"不在这里，而在
    kb/embedding.py 与 kb/rerank.py，它们基于本类的通用能力各自实现；
  · 不自己做重试与降级——max_retries=0，重试交给 call_with_retry，避免双重重试；
  · 不拼提示词——messages 由各业务调用方组装后原样透传。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import openai
from openai._base_client import make_request_options

from .config import KbConfig, LlmConfig
from .errors import DataError, NetworkError, ParamError, QuotaError, StudyPilotError
from .net.budget import bounded_timeout, remaining_seconds


def _classify_openai_error(exc: BaseException) -> StudyPilotError:
    """把 openai SDK 抛出的异常归到四类之一（见 errors.py 的四类定义）。

    放在本模块而不是 errors.py，是为了让 errors.py 保持零 openai 依赖。
    """
    if isinstance(exc, StudyPilotError):
        return exc
    # 超时 / 连接失败 / 5xx → 网络类，可重试
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return NetworkError(f"{exc.__class__.__name__}: {exc}", cause=exc)
    if isinstance(exc, openai.InternalServerError):
        return NetworkError(f"HTTP {exc.status_code}: {exc.message}", cause=exc)
    # 额度 / 速率 → 限额类，不重试
    if isinstance(exc, openai.RateLimitError):
        return QuotaError(f"HTTP {exc.status_code}: {exc.message}", cause=exc)
    # 请求 / 输入非法 → 参数类，不重试，改输入
    if isinstance(
        exc,
        (openai.BadRequestError, openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError),
    ):
        return ParamError(f"HTTP {exc.status_code}: {exc.message}", cause=exc)
    # 返回结构 / 字段不符 → 数据类，不重试，走降级
    if isinstance(exc, openai.APIResponseValidationError):
        return DataError(f"响应结构与模型不符：{exc}", cause=exc)
    # 兜底：其余 openai 错误（未列出的 4xx 等）按参数类处理，不重试
    if isinstance(exc, openai.APIError):
        return ParamError(f"{exc.__class__.__name__}: {exc}", cause=exc)
    return DataError(f"未归类错误：{exc.__class__.__name__}: {exc}", cause=exc)


class LLMClient:
    """通用模型网关。只面向聊天（invoke / invoke_stream）与通用请求（request）。"""

    def __init__(self, config: LlmConfig | KbConfig, *, timeout: float = 60.0):
        self._cfg = config
        self._timeout = timeout
        # max_retries=0：把"重试与否"完全交给 call_with_retry，避免 SDK 内部先偷偷重试。
        self._client = openai.OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            max_retries=0,
            timeout=timeout,
        )

    def _chat_options(self, extra_body):
        options = dict(extra_body or {})
        if isinstance(self._cfg, LlmConfig):
            options.setdefault("enable_thinking", self._cfg.enable_thinking)
        if options.get("enable_thinking") is None:
            options.pop("enable_thinking", None)
        elif type(options["enable_thinking"]) is not bool:
            raise ParamError("enable_thinking 必须是布尔值，或用 None 表示不发送", step="llm.request")
        return {"extra_body": options} if options else {}

    def invoke(
        self,
        messages,
        *,
        model: str | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> str:
        """非流式：发一次请求，返回整段文本。model 缺省用 config.text_model。"""
        kwargs: dict[str, Any] = {"model": model or self._cfg.text_model, "messages": messages}
        if remaining_seconds() is not None:
            kwargs["timeout"] = bounded_timeout(self._timeout)
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs.update(self._chat_options(extra_body))
        try:
            completion = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 必须归一，任何异常都转成 StudyPilotError
            raise _classify_openai_error(exc) from exc
        try:
            return completion.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise DataError(f"chat/completions 返回结构不符：{exc}", service="模型服务") from exc

    def invoke_stream(
        self,
        messages,
        *,
        model: str | None = None,
        temperature: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """流式：逐段 yield 文本增量。网络 / 解析错误在迭代过程中同样归一抛出。"""
        kwargs: dict[str, Any] = {
            "model": model or self._cfg.text_model,
            "messages": messages,
            "stream": True,
        }
        if remaining_seconds() is not None:
            kwargs["timeout"] = bounded_timeout(self._timeout)
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs.update(self._chat_options(extra_body))
        try:
            stream = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise _classify_openai_error(exc) from exc
        try:
            for chunk in stream:
                remaining_seconds()
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except Exception as exc:  # noqa: BLE001
            raise _classify_openai_error(exc) from exc
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()

    def request(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        """任意 OpenAI 兼容端点的通用 POST，返回原始 JSON dict。

        供 kb/rerank.py 这类"没有 SDK 类型化方法"的端点使用；网络与错误归一都在这里，
        调用点只做结果解析。
        """
        try:
            return self._client.post(
                path,
                body=body,
                cast_to=dict,
                options=make_request_options(timeout=bounded_timeout(self._timeout), security={"bearer_auth": True}),
            )
        except Exception as exc:  # noqa: BLE001
            raise _classify_openai_error(exc) from exc

    def _embeddings(self, texts, *, model: str) -> Any:
        """调用 embeddings 端点，返回 SDK 的类型化结果（供 kb/embedding.py 解析）。

        用 SDK 的类型化方法而不是通用 request：SDK 会把服务商默认的 base64 向量解码回
        float，省得我们自己处理编码。
        """
        kwargs = {"timeout": bounded_timeout(self._timeout)} if remaining_seconds() is not None else {}
        try:
            return self._client.embeddings.create(model=model, input=list(texts), **kwargs)
        except Exception as exc:  # noqa: BLE001
            raise _classify_openai_error(exc) from exc
