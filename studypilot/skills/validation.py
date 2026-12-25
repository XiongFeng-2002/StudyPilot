"""Declared output checks and a shared two-generation limit, without publication."""

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Callable, Mapping

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable

from ..errors import DataError, ParamError
from ..net.budget import BudgetExceeded, remaining_seconds


Check = Callable[[Any], str | None]


def _json_value(value):
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError("JSON object keys must be strings")
            _json_value(child)
    elif type(value) is list:
        for child in value:
            _json_value(child)
    elif (value is not None and type(value) not in (str, bool, int, float)
          or type(value) is float and not math.isfinite(value)):
        raise ValueError("Expected finite JSON values")


@dataclass(frozen=True)
class CheckedOutput:
    skill_name: str | None
    skill_version: str | None
    attempts: int
    value: Any = None
    errors: tuple[str, ...] = ()
    prompt_version: str | None = None

    @property
    def passed(self) -> bool:
        return not self.errors

    @property
    def annotation(self) -> str | None:
        return None if self.passed else "[本节未完成]"


class OutputValidator:
    def __init__(self, spec: Mapping, checks: Mapping[str, Check]):
        if not isinstance(spec, Mapping) or not isinstance(checks, Mapping):
            raise ParamError("生成规范与检查注册表必须是映射", step="skill.validate")
        self.prompt_version = spec.get("prompt_version")
        if "prompt_version" in spec:
            if not isinstance(self.prompt_version, str) or not self.prompt_version.strip():
                raise ParamError("生成规范需要非空提示词版本", step="skill.validate")
            self.name, self.version = None, None
        else:
            # Preserve existing generation provenance, never infer a prompt version from it.
            self.name, self.version = spec.get("name"), spec.get("version")
            if any(not isinstance(v, str) or not v.strip() for v in (self.name, self.version)):
                raise ParamError("生成规范缺少提示词版本或历史名称/版本", step="skill.validate")
        schema, names = deepcopy(spec.get("output_contract")), spec.get("verify")
        if schema is None or not isinstance(names, list) or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ParamError("生成规范需要输出契约和检查名称列表", step="skill.validate")
        if len(set(names)) != len(names) or any(n not in checks or not callable(checks[n]) for n in names):
            raise ParamError("verify 存在重复、未登记或不可调用的检查项", step="skill.validate")
        try:
            _json_value(schema)
            Draft202012Validator.check_schema(schema)
        except (SchemaError, ValueError, RecursionError) as exc:
            raise ParamError("生成规范输出契约不是合法 JSON Schema", step="skill.validate") from exc
        # Empty retrieval registry prevents schema references from reading files or making HTTP requests.
        self._validator = Draft202012Validator(schema, registry=Registry())
        self._checks = tuple((name, checks[name]) for name in names)

    def errors(self, value: Any) -> tuple[str, ...]:
        remaining_seconds()
        try:
            _json_value(value)
        except (ValueError, RecursionError):
            return ("产出不是合法的有限 JSON 数据",)
        try:
            errors = tuple(f"{error.json_path}: {error.message}" for error in self._validator.iter_errors(value))
        except Unresolvable as exc:
            raise ParamError("输出契约引用无法在本文件内解析，不读取外部文件或服务", step="skill.validate") from exc
        if errors:
            return errors
        errors = []
        for name, check in self._checks:
            remaining_seconds()
            error = check(deepcopy(value))
            if error is not None:
                if not isinstance(error, str) or not error.strip():
                    raise ParamError("机器检查必须返回非空错误文本或 None", step="skill.validate")
                errors.append(f"{name}: {error}")
        return tuple(errors)


def generate_checked(
    spec: Mapping,
    generate: Callable[[tuple[str, ...]], Any],
    *,
    checks: Mapping[str, Check],
    mark_failed: Callable[[CheckedOutput], Any],
) -> CheckedOutput:
    """Generate parsed data once, retry invalid output once, then persist failure via the owner.

    The callback is one generation without its own format/check retry. It receives prior
    errors and raises DataError for decoding failures. Network/quota/budget/programming
    errors propagate. Publication remains the owner's job, after checking passed.
    """
    if not callable(generate) or not callable(mark_failed):
        raise ParamError("生成和异常保存必须提供可调用入口", step="skill.generate")
    validator = OutputValidator(spec, checks)
    errors = ()
    for attempt in (1, 2):
        remaining_seconds()
        try:
            value = deepcopy(generate(errors))
        except BudgetExceeded:
            raise
        except DataError as exc:
            errors = (str(exc) or "产出解析失败",)
        else:
            errors = validator.errors(value)
            if not errors:
                remaining_seconds()
                return CheckedOutput(validator.name, validator.version, attempt, value, prompt_version=validator.prompt_version)
    result = CheckedOutput(validator.name, validator.version, 2, errors=errors, prompt_version=validator.prompt_version)
    remaining_seconds()
    mark_failed(result)  # A failed write propagates; never regenerate already attempted output here.
    return result
