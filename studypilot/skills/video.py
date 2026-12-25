"""Independent video generation prompts/contracts; operation Skills are not generation input."""

from copy import deepcopy
import json

from ..errors import DataError, ParamError
from .loader import SkillLoader
from .validation import generate_checked


def video_skill(skill=None):
    """Historical whole-flow helper; current generation never calls this loader."""
    value = SkillLoader().get("video-notes") if skill is None else deepcopy(skill)
    if not isinstance(value, dict) or value.get("name") != "video-notes" or not isinstance(value.get("content"), str):
        raise ParamError("视频产线需要 video-notes Skill", step="skill.video")
    return value


_FACT_RULES = """字幕是事实依据；画面用于补充动作、场景等可见信息。字幕与画面描述冲突时以字幕为准。
不根据常识补充输入没有的事实；归属不明确时不要猜测或补全。
区分不同对象、事件和条件，不能混合各自的原因和结果。
每条要点须能独立理解，保留必要的对象、事件和条件，不依赖 topic 或相邻要点交代背景。
标记为“[缺画面]”或没有画面描述时，不要编造画面内容，以字幕为主。
"""
_PROMPTS = {
    "segment": """你是视频内容摘要助手，只整理本次输入，不调用工具。
""" + _FACT_RULES + """
输出对象：{{"topic":"简短话题名","summary":"一段话概括","points":["独立要点"]}}。
topic 和 summary 不得为空；points 通常为 2-5 条，内容很少时可少于两条，不凑数。
一个处理段可包含多个事件或条件，summary 须分别说明，不能混合各自的原因和结果。
只输出 JSON，不要 Markdown 围栏或解释；收到校验错误时根据相同输入纠正。

字幕：
{transcript}

画面描述：
{descriptions}
""",
    "merge": """你是视频笔记合并助手，只重组已有段摘要，不调用工具。
""" + _FACT_RULES + """
输入每段带本次输入序号、时间区间、topic、summary、points。
输出数组：[{{"section":"章节标题","items":[{{"text":"条目文本","seg_index":0}}]}}]。
按话题或事件分章节；同一输入段可生成多个章节，连贯单话题不要硬拆。
即使章节标题已说明对象，每条正文也不能省略必要限定。
相邻段重复的内容可去重，但不能抹掉不同事件或条件的区别，不能把它们的事实拼成同一因果关系。
只重组输入明确的事实，不能补猜归属或关联。
seg_index 必须来自本次输入序号，不是原计划段编号；每条必须指认来源，不要自己生成时间戳。
时间戳由程序根据 seg_index 查原段起点；异常标记也由程序追加，不冒充有效正文。
只输出 JSON，不要 Markdown 围栏或解释；收到校验错误时根据相同输入纠正。

各段摘要：
{notes_text}
""",
}
_CONTRACTS = {
    "segment": {"type": "object", "required": ["topic", "summary", "points"], "properties": {
        "topic": {"type": "string", "minLength": 1}, "summary": {"type": "string", "minLength": 1},
        "points": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}}}},
    "merge": {"type": "array", "minItems": 1, "items": {"type": "object", "required": ["section", "items"],
        "properties": {"section": {"type": "string", "minLength": 1}, "items": {"type": "array", "minItems": 1,
            "items": {"type": "object", "required": ["text", "seg_index"], "properties": {
                "text": {"type": "string", "minLength": 1}, "seg_index": {"type": "integer", "minimum": 0}}}}}}},
}


def video_generation(stage, declaration=None):
    """Snapshot a trusted stage declaration, independent of the Agent's selected Skill."""
    if stage not in _PROMPTS:
        raise ParamError("未知视频生成阶段", step="video.generation")
    value = deepcopy(declaration) if declaration is not None else {
        "prompt_version": f"video-{stage}-v1", "prompt": _PROMPTS[stage],
        "output_contract": deepcopy(_CONTRACTS[stage]),
        "verify": ["nonblank"] if stage == "segment" else ["nonblank", "source-segment"],
    }
    if (not isinstance(value, dict) or not isinstance(value.get("prompt"), str) or not value["prompt"].strip()
            or not isinstance(value.get("prompt_version"), str) or not value["prompt_version"].strip()):
        raise ParamError("视频生成规范需要提示词与非空版本", step="video.generation")
    return value


def _nonblank(value):
    if isinstance(value, dict):
        texts = [value["topic"], value["summary"], *value["points"]]
    else:
        texts = [text for section in value for text in (section["section"], *(e["text"] for e in section["items"]))]
    if any(not t.strip() for t in texts):
        return "必需的标题、摘要和正文不能是空白文本"
    if any(t.strip() in ("[本节未完成]", "[画面缺失]") for t in texts):
        return "异常标记只能由程序追加，不能作为模型产出的正文"
    return None


def checked_video_output(declaration, stage, generate, mark_failed, *, starts=()):
    """One stage contract, two total content attempts; generate itself is one-shot."""
    selected = video_generation(stage, declaration)
    if stage == "merge" and (not starts or any(type(t) is not int or t < 0 for t in starts)):
        raise ParamError("合并输入缺少有效视频时间定位", step="skill.video")

    def source_segment(value):
        if stage == "merge" and any(type(e["seg_index"]) is not int or not 0 <= e["seg_index"] < len(starts)
                                    for s in value for e in s["items"]):
            return "seg_index 必须指向本次输入中的段，时间戳由程序查表"
        return None

    return generate_checked(selected, generate, checks={"nonblank": _nonblank, "source-segment": source_segment},
                            mark_failed=mark_failed)


def parse_output(raw):
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except ValueError as exc:
        raise DataError("笔记产出不是合法 JSON", step="skill.video") from exc


def retry_prompt(prompt, errors):
    if not errors:
        return prompt
    return prompt + "\n\n上次产出未通过校验，请根据相同输入纠正：\n" + json.dumps(errors, ensure_ascii=False)
