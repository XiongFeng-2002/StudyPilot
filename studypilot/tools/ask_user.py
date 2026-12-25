"""Ask once and let the existing runtime bind and consume the reply."""

from ..errors import ParamError
from .contract import ToolResult


def ask_user(question: str) -> ToolResult:
    if not isinstance(question, str) or not question.strip():
        raise ParamError("追问必须是非空文本", step="tool.ask_user")
    return ToolResult.waiting(question, wait_for="user", data={"question": question})
