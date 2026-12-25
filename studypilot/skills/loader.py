"""Bundled Markdown/YAML skills, metadata discovery and named loading."""

from copy import deepcopy
from importlib.resources import files
import re

import yaml

from ..errors import DataError, ParamError
from ..tools.contract import ToolParam, ToolResult, ToolSpec


METADATA_FIELDS = ("name", "description")
REQUIRED_FIELDS = (*METADATA_FIELDS, "version")
LOAD_SKILL_SPEC = ToolSpec(
    name="load_skill",
    purpose="加载已声明 Skill 的完整方法及版本，供当前任务按需使用",
    params=(ToolParam("name", "Skill 元数据中声明的名称，不是文件路径"),),
    boundary="只加载内置名单中的方法；不处理材料、不执行 verify、不授予处理权限",
    when_to_use="根据 Skill 元数据判断当前任务需要该方法时；未匹配时无需加载",
)


def parse_skill(text: str) -> dict:
    """Validate the file envelope; contract interpretation belongs to the validation layer."""
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        raise DataError("Skill 必须以 YAML frontmatter 开头", step="skill.parse")
    try:
        end = lines.index("---", 1)
        data = yaml.safe_load("\n".join(lines[1:end]))
    except (ValueError, yaml.YAMLError) as exc:
        raise DataError("Skill frontmatter 不合法或未闭合", step="skill.parse") from exc
    if not isinstance(data, dict) or any(key not in data or data[key] is None for key in REQUIRED_FIELDS):
        raise DataError("Skill 缺少 name/description/version", step="skill.parse")
    if any(not isinstance(data[key], str) or not data[key].strip() for key in (*METADATA_FIELDS, "version")):
        raise DataError("Skill 名称、描述和版本必须是非空文本", step="skill.parse")
    if re.fullmatch(r"[a-z][a-z0-9-]*", data["name"]) is None:
        raise DataError("Skill 名称只能使用小写字母、数字和连字符", step="skill.parse")
    if not "\n".join(lines[end + 1:]).strip():
        raise DataError("Skill 方法正文不能为空", step="skill.parse")
    return {key: data[key] for key in (*REQUIRED_FIELDS, "output_contract", "verify") if key in data} | {"content": text}


class SkillLoader:
    """One immutable catalog snapshot; only selected content is sent to the model."""

    def __init__(self, directory=None):
        self._skills = {}
        root = files("studypilot.skills") if directory is None else directory
        try:
            for source in sorted(root.iterdir(), key=lambda item: item.name):
                if source.is_file() and source.name.endswith(".md"):
                    skill = parse_skill(source.read_text(encoding="utf-8"))
                    if skill["name"] in self._skills:
                        raise DataError("Skill 名称重复，不能决定加载哪个版本", step="skill.load")
                    self._skills[skill["name"]] = skill
        except (OSError, UnicodeError) as exc:
            raise DataError("无法读取 Skill 目录或文件", step="skill.load") from exc

    def metadata(self) -> tuple[dict, ...]:
        return tuple({key: skill[key] for key in METADATA_FIELDS} for skill in self._skills.values())

    def get(self, name: str) -> dict:
        if not isinstance(name, str) or name not in self._skills:
            raise ParamError("未定义的 Skill 名称；请从 Skill 元数据中选择", step="skill.load")
        return deepcopy(self._skills[name])

    def load_skill(self, name: str) -> ToolResult:
        skill = self.get(name)
        return ToolResult.ok({key: skill[key] for key in ("name", "version", "content")})
