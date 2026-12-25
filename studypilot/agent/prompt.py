"""Versioned orchestration rules and message assembly, without model calls."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files

from ..config import ContextConfig
from ..errors import DataError, ParamError
from .context import TaskContext, ToolObservation, render_context
from .registry import ToolRegistry


@dataclass(frozen=True)
class SystemPrompt:
    version: str
    content: str

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.version) is None:
            raise ParamError("提示词版本必须是非空版本标识", step="prompt.load")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ParamError("系统提示词不能为空", step="prompt.load")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AgentInput:
    messages: list[dict[str, str]]
    prompt_version: str
    prompt_sha256: str

    def metadata(self) -> dict[str, str]:
        """Version provenance for future turn/trace records; no persistence here."""
        return {"prompt_version": self.prompt_version, "prompt_sha256": self.prompt_sha256}


def load_system_prompt() -> SystemPrompt:
    """Read the fixed bundled asset, not a path or prompt supplied by a user/tool."""
    try:
        raw = files("studypilot.agent").joinpath("prompts/system.json").read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise DataError("无法读取系统提示词文件", step="prompt.load") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise DataError("系统提示词文件不是合法 JSON", step="prompt.load") from exc
    if not isinstance(data, dict):
        raise DataError("系统提示词文件必须是对象", step="prompt.load")
    instructions = data.get("instructions")
    if not isinstance(instructions, list) or not instructions or any(
        not isinstance(line, str) or not line.strip() for line in instructions
    ):
        raise DataError("系统提示词 instructions 必须是非空文本列表", step="prompt.load")
    try:
        return SystemPrompt(data.get("version"), "\n\n".join(instructions))
    except ParamError as exc:
        raise DataError(f"系统提示词结构不合法：{exc}", step="prompt.load") from exc


def build_agent_input(
    user_message: str,
    registry: ToolRegistry,
    *,
    conversation: Sequence[Mapping[str, str]] = (),
    skills: Sequence[Mapping[str, str]] | None = None,
    history: Sequence[ToolObservation] = (),
    task: TaskContext | None = None,
    config: ContextConfig | None = None,
) -> AgentInput:
    """Assemble one trusted system message and one data/context message for the runtime."""
    prompt = load_system_prompt()
    context = render_context(user_message, registry, conversation=conversation, skills=skills,
                             history=history, task=task, config=config)
    return AgentInput(
        messages=[{"role": "system", "content": f"[提示词版本：{prompt.version}]\n{prompt.content}"},
                  {"role": "user", "content": context}],
        prompt_version=prompt.version,
        prompt_sha256=prompt.sha256,
    )
