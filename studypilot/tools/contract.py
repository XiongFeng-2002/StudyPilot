"""工具契约：agent 可见的工具声明与统一返回结构。

两件事，各管一头：

```
ToolSpec     一个工具对 agent 的**全部可见信息**，只有五要素：
             名字 / 用途 / 参数 / 边界 / 何时用。
             agent 看不到的有：实现、凭据、内部步骤。

ToolResult   工具的**唯一返回形态**：完成 / 未完成 / 降级 + 原因 + 结构化数据。
             工具失败不抛异常，而是返回「未完成 + 原因」，
             由 agent 决定是等、换路，还是告诉用户。
```

本模块不实现任何工具行为，也不写提示词、执行阶段或管理 MCP 连接。
这些职责分别由具体工具模块、运行时与 MCP 层承担。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..errors import DataError, ParamError


class ToolOutcome(str, Enum):
    """一次工具调用收敛成三种结果之一。

    失败没有单独的一类：工具的失败就是「未完成 + 原因」。
    降级是「有损但可用」，与未完成的区别在于**事情办成了、只是少了点东西**。
    """

    OK = "ok"                  # 完成：拿到了要的结果
    INCOMPLETE = "incomplete"  # 未完成：做不到，附原因，交给 agent 决定下一步
    DEGRADED = "degraded"      # 降级：有损但可用（如检索退回 BM25），附原因


@dataclass(frozen=True)
class ToolParam:
    """一个参数：名字 + 给人话的说明；required 决定调用前的必填校验。"""

    name: str
    description: str
    required: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ParamError("工具参数缺名字")
        if not self.description.strip():
            raise ParamError(f"工具参数 {self.name!r} 缺说明")


@dataclass(frozen=True)
class ToolSpec:
    """工具声明：五要素齐全才允许构造——缺一项就是没设计好的工具（纪律七）。"""

    name: str
    purpose: str
    params: tuple[ToolParam, ...]
    boundary: str
    when_to_use: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", tuple(self.params))
        for field_name in ("name", "purpose", "boundary", "when_to_use"):
            if not str(getattr(self, field_name)).strip():
                raise ParamError(f"工具声明缺 {field_name}：{self.name!r}")
        seen: set[str] = set()
        for p in self.params:
            if not isinstance(p, ToolParam) or not p.name.strip():
                raise ParamError(f"工具 {self.name} 的参数声明非法：{p!r}")
            if p.name in seen:
                raise ParamError(f"工具 {self.name} 的参数重复：{p.name}")
            seen.add(p.name)

    def render(self) -> str:
        """完整五要素；只有基础或已加载工具进入当前上下文。"""
        params = "；".join(
            f"{p.name}（{'必填' if p.required else '可选'}）：{p.description}"
            for p in self.params
        ) or "无"
        return "\n".join(
            (
                f"工具：{self.name}",
                f"用途：{self.purpose}",
                f"参数：{params}",
                f"边界：{self.boundary}",
                f"何时用：{self.when_to_use}",
            )
        )


@dataclass(frozen=True)
class ToolResult:
    """统一返回结构：三种结果 + 原因 + 结构化数据。

    构造时就强制结构合法：完成不带原因；未完成 / 降级必须给原因。
    等待仍是未完成，data.state=waiting 且 wait_for=user/processing；普通失败没有等待标记。
    这样下游（agent 循环 / 轨迹 / 评测）拿到的一定是**能解释**的结果，
    不会出现"失败了但没有说为什么"。
    """

    outcome: ToolOutcome
    reason: str | None = None
    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, ToolOutcome):
            raise ParamError("工具结果的 outcome 必须是 ToolOutcome")
        if self.reason is not None and not isinstance(self.reason, str):
            raise ParamError("工具结果的 reason 必须是字符串")
        if not isinstance(self.data, Mapping):
            raise ParamError("工具结果的 data 必须是键值映射")
        object.__setattr__(self, "data", dict(self.data))
        if self.outcome is ToolOutcome.OK:
            if self.reason is not None:
                raise ParamError("完成的工具结果不该带原因")
        elif not (self.reason or "").strip():
            raise ParamError(f"{self.outcome.value} 的工具结果必须给原因")
        if self.data.get("state") == "waiting":
            if self.outcome is not ToolOutcome.INCOMPLETE:
                raise ParamError("等待必须使用 incomplete 结果")
            if self.data.get("wait_for") not in ("user", "processing"):
                raise ParamError("等待必须说明 wait_for=user 或 processing")
        elif "wait_for" in self.data:
            raise ParamError("wait_for 只能用于 state=waiting 的结果")

    @classmethod
    def ok(cls, data: Mapping[str, Any] | None = None) -> ToolResult:
        return cls(outcome=ToolOutcome.OK, data=dict(data or {}))

    @classmethod
    def incomplete(cls, reason: str, data: Mapping[str, Any] | None = None) -> ToolResult:
        return cls(outcome=ToolOutcome.INCOMPLETE, reason=reason, data=dict(data or {}))

    @classmethod
    def waiting(cls, reason: str, *, wait_for: str, data: Mapping[str, Any] | None = None) -> ToolResult:
        """等待用户或后台处理；任务绑定与完成事件由运行时管理。"""
        payload = dict(data or {})
        if "state" in payload or "wait_for" in payload:
            raise ParamError("等待的 state/wait_for 由 waiting 参数指定，不能在 data 中重复填写")
        payload.update(state="waiting", wait_for=wait_for)
        return cls.incomplete(reason, payload)

    @classmethod
    def degraded(cls, reason: str, data: Mapping[str, Any] | None = None) -> ToolResult:
        return cls(outcome=ToolOutcome.DEGRADED, reason=reason, data=dict(data or {}))

    @property
    def is_ok(self) -> bool:
        return self.outcome is ToolOutcome.OK

    @property
    def is_waiting(self) -> bool:
        return self.outcome is ToolOutcome.INCOMPLETE and self.data.get("state") == "waiting"

    def to_dict(self) -> dict[str, Any]:
        """给轨迹 / MCP / 前端用的可序列化形态。"""
        return {"outcome": self.outcome.value, "reason": self.reason, "data": dict(self.data)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ToolResult:
        """把外部来的（MCP / JSON）返回值解析回来；结构不符抛 DataError，不静默兜底。"""
        if not isinstance(payload, Mapping):
            raise DataError(f"工具返回不是键值映射：{type(payload).__name__}")
        raw = payload.get("outcome")
        try:
            outcome = ToolOutcome(raw)
        except ValueError as exc:
            raise DataError(f"工具返回的 outcome 非法：{raw!r}") from exc
        reason = payload.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise DataError(f"工具返回的 reason 不是字符串：{type(reason).__name__}")
        data = payload.get("data")
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise DataError(f"工具返回的 data 不是键值映射：{type(data).__name__}")
        try:
            return cls(outcome=outcome, reason=reason, data=dict(data))
        except ParamError as exc:
            raise DataError(f"工具返回结构不合法：{exc}") from exc


# ---- 工具声明（agent 可见的动作）----
# 这里只有**契约**，没有实现：具体行为由 ask_user、读工具、视频阶段、
# 检索与笔记生成等模块绑定。工具描述写得含糊，模型就选不对工具，
# 因此声明与实现分开维护。

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="list_materials",
        purpose="查询材料目录或指定材料的状态与笔记/检索能力，可按材料ID、状态及活动时间过滤；默认按最近活动时间倒序。",
        params=(
            ToolParam("material_id", "只查询这份材料；已确认该ID对应用户本次目标时传入。仅知道侧栏ID不等于已定位用户点名的材料；按名称找候选时不传此筛选", required=False),
            ToolParam("status", "只看某个状态的材料（received / probing / ready / processing / done / failed）", required=False),
            ToolParam("limit", "最多返回几条，缺省 20", required=False),
            ToolParam("active_after", "最近活动时间下界（含），Unix 秒数；与查询前的活动时间比较", required=False),
            ToolParam("active_before", "最近活动时间上界（含），Unix 秒数", required=False),
        ),
        boundary=(
            "只读（访问时间更新除外）。先按查询前活动时间筛选、倒序返回快照，再刷新命中材料的活动时间；limit 为 1–200；"
            "只返回清单与状态，不返回材料内容；已删除的材料不出现；has_more表示还有符合筛选条件但未返回的材料；"
            "最终笔记完成后是否可读、可用检索路径的数据条件与向量索引完成分别呈现，不能仅凭 done 判断全部能力；"
            "最终笔记可读不等于覆盖全材料，具体覆盖范围与缺失段/页由 get_note 返回；"
            "video_stages.segments_total 是处理段数量，不是笔记章节数量；"
            "模型看到PDF解析/图表与页批次处理进度概览，不在目录展开逐页覆盖或图表明细；详细覆盖/缺失由get_note读取。"
            "原文或描述已保存不等于笔记完成。material_id与其他筛选条件同时生效，空结果不代表全库没有材料。"
            "查询参数中的material_id仅是目录筛选，不会自动加入任务材料或授予处理权限。"
        ),
        when_to_use=(
            "已确认用户目标对应的ID、需查该材料处理进度时按ID查询；读取或交付已有笔记可直接get_note。"
            "用户按名称指定材料但尚未对应ID，或用「我之前学过的那个」等指代时，先查询候选目录；不能用不匹配的侧栏ID代替定位。"
            "候选名称不能唯一对应时追问；has_more为true时目录未穷尽，不能宣称全库不存在，也不能静默退回侧栏材料。"
        ),
    ),
    ToolSpec(
        name="get_note",
        purpose="读取指定材料的身份（material_id、title、kind）及按章节组织的已提交最终笔记正文（条目 + 定位），获取材料或指定章节的连贯内容。",
        params=(
            ToolParam("material_id", "材料 id", required=True),
            ToolParam("section", "按章节名精确匹配条目", required=False),
        ),
        boundary=(
            "只读（访问时间更新除外）。仅在 notes_merged_at 有完成标记时返回最终笔记，不暴露合并前的临时段条目；"
            "材料存在时身份字段取自同一材料记录，交付时以此绑定正文；title为空时只称材料ID，不借用其他材料名。"
            "未合并时只可见失败标记，不开放中间正文，不把旧 notes 的存在当作完成；"
            "最终笔记若含未完成段，须说明缺失段与覆盖范围；笔记不能代替原文，也不保证收录全部事实。"
            "有效正文条目的label由程序生成；交付或基于条目回答时沿用实际label，不自行拼接、缩减或扩展页码。异常标记与无法定位的条目没有可用label，不能据此编造引用。"
            "notes 中的 section 是笔记章节名；PDF的pages为条目实际来源页，page仅是兼容起始锚点，不代表完整出处。报告章节数量时按实际返回条目的 section 去重统计，"
            "coverage 是处理覆盖：视频按段，PDF按物理页输入（missing_pages），不是章节目录；按 section 筛选不代表全部章节。"
            "PDF页输入已处理不等于每页均有条目或全部事实已收录，旧覆盖未知时不自动重做。"
            "检索索引针对最终笔记条目，转写与画面描述已保存不等于全部进入检索索引；"
            "原文核对由 read_source 提供，是否可用以其实际返回为准。"
        ),
        when_to_use="需要阅读或交付笔记，或依据材料/章节的连贯内容进行整体概括、结构梳理和逐项说明时。",
    ),
    ToolSpec(
        name="search_notes",
        purpose="根据问题检索已保存的最终笔记，返回相关证据正文、来源定位与客观检索状态。",
        params=(
            ToolParam("question", "本次查找证据的问题或检索描述", required=True),
            ToolParam("material_id", "限定检索材料；省略时检索全库", required=False),
        ),
        boundary=(
            "只读，不生成答案，也不判断证据是否足够回答整个问题。ok仅表示检索执行成功，不代表问题已答全。"
            "结果按相关性选取，不代表完整笔记，也不保证覆盖检索范围内的每份材料。"
            "evidence为实际返回的笔记预览，含正文、章节、来源和truncated；实际检索范围及降级/失败独立返回。"
            "data.found=false只表示当前范围内笔记未命中，不代表原材料没有信息；材料未处理、索引未完成与服务失败不等于未命中。"
            "由主Agent结合用户目标判断是否补查、如何回答；部分信息有据时可以回答已有部分并说明缺口。"
            "成功或降级结果可沿用evidence的真实label，最终仍核验正文与定位未变化；服务失败、来源变化或定位错误不适用。"
            "不自动启动材料处理或笔记生成。"
            "引用标签须原样保留，如 [材料1/条目2/00:00:03.000]、[材料1/条目2/第3页] 或 [材料1/条目2/第2、5页]；多来源不能缩成一个页码或未实际引用的页范围。"
        ),
        when_to_use="需要从笔记中定位与问题相关的证据时；完整材料或章节的连贯内容由get_note读取。",
    ),
    ToolSpec(
        name="read_source",
        purpose="按视频时间段读取已存字幕转写与采样帧组的VLM画面描述，或按物理页码读取已解析PDF正文。",
        params=(
            ToolParam("material_id", "材料 id", required=True),
            ToolParam("start_ms", "视频起点，毫秒", required=False),
            ToolParam("end_ms", "视频终点，毫秒", required=False),
            ToolParam("page", "PDF物理起始页，从1开始，不是印刷页码；不传则正文预览", required=False),
            ToolParam("page_end", "PDF物理结束页，包含该页；省略则只读page一页", required=False),
            ToolParam("pages", "PDF实际来源页列表，如[2,5]；与page/page_end互斥，不读取中间页", required=False),
        ),
        boundary=(
            "只读（访问时间更新除外）。只读取已落库产物，不做总结、不改写、不重新解析；视频使用左闭右开时间区间，"
            "segments/text及顶层时间仅表示相交字幕的完整原句与实际范围，不按文字比例裁剪。"
            "visual_groups独立返回相交帧组的完整VLM描述、group_id及首末采样时间；"
            "帧组首末采样时间均包含在组内，查询区间左闭右开；跨组返回各组，不合并、不裁句、不用邻近组填空隙。"
            "VLM描述可能含请求区间外信息，不是逐秒原画面或发言原文，不保证覆盖整个请求区间；"
            "保留帧组ID与采样范围，不使用字幕原文引用标签为画面描述背书，冲突仍以字幕为主。"
            "无字幕但有画面描述时返回degraded且transcript_available=false，不提供字幕text/顶层定位；"
            "缺失描述不触发重生成，也不妨碍读取已有字幕；两者都不可用或区间非法时明确说明，未命中不代表原材料没有内容。"
            "PDF按page至page_end（含两端）或pages指定的实际页列表读取已有逐页正文，越界明确报错；不能与视频时间混用。"
            "pages分别保留各页文本，引用用实际返回且有正文的页，如[材料1/第2页]；不把整段内容归为起始页。"
            "不传page时仅提供正文预览；逐页缓存缺失时明确不可用，不用跨页合并块、图表VLM描述或笔记冒充原文。"
        ),
        when_to_use=(
            "需要阅读或核对已保存的原文措辞、数字、上下文，或查看已存画面描述时。"
        ),
    ),
    ToolSpec(
        name="ask_user",
        purpose="向用户追问缺失信息，或确认长任务的材料、处理范围与可能费用。",
        params=(ToolParam("question", "要问用户的话", required=True),),
        boundary=(
            "返回 incomplete + data.state=waiting、data.wait_for=user，暂停本轮推理等待用户回答；"
            "用于意图不清、关键信息缺失或长任务开跑前确认；答复绑定当前任务、原问题与待处理材料；"
            "不估计或承诺处理耗时；费用未知则说明未知，不编造报价或结算方式；"
            "不要重复追问已明确的信息或同任务已有的有效确认，也不要用它代替说明「当前笔记中未找到」。"
        ),
        when_to_use="目标不明确、必须选择而用户没说，或需要确认长任务的成本与范围时。",
    ),
)


_STAGE_BOUNDARY = (
    "慢且可能产生费用；先用 ask_user 确认当前任务、材料、约定阶段范围与可能费用，不估计处理耗时；"
    "确认由运行时记录和检查，不是模型可填参数；更换材料、主动重做或重启后的新任务重新确认。"
    "仅执行当前阶段，前置输入不足明确拒绝，不自动推进下一阶段；已有产物幂等复用，只补缺失单元。"
    "主流程后台托管时返回 incomplete + data.state=waiting、data.wait_for=processing 及进度，完成事件继续原任务，"
    "不让模型反复轮询；同材料互斥，同阶段复用其进度/结果。返回阶段完成/降级/覆盖，不冒充整份材料完成。"
)
VIDEO_TOOL_SPECS = tuple(
    ToolSpec(name, purpose, (ToolParam("material_id", "材料 id"),), _STAGE_BOUNDARY + boundary, when)
    for name, purpose, boundary, when in (
        ("transcribe_video", "提取视频音频，完成 ASR 并保存转写。", "不分段、不读图、不生成笔记。", "缺少完整转写时。"),
        ("segment_video", "根据已有转写生成并保存话题分段计划。", "需要完整转写；不重做 ASR，不生成描述/笔记。", "已有转写但缺分段计划时。"),
        ("describe_video", "按已有计划抽帧、去重分组、理解画面并保存描述。", "需要分段计划；不自动生成段摘要或最终笔记。", "需要补充尚未完成的画面描述时。"),
        ("generate_video_notes", "利用已有输入生成段摘要、合并笔记并衔接索引。", "保留未完成段/缺画面说明，不重做 ASR/VLM；只缺索引时只补索引。", "输入已就绪而缺最终笔记，或需要补缺失摘要/索引时。"),
    )
)
PAPER_TOOL_SPECS = (
    ToolSpec("parse_document", "解析文本型PDF，保存结构化正文及图表VLM描述。",
             (ToolParam("material_id", "材料 id"),),
             _STAGE_BOUNDARY + "拒绝疑似扫描/整页纯位图，不做正文OCR；图表描述单独保存，不冒充原文。"
             "复用已有解析和逐图描述；不生成笔记或索引，解析完成不代表整份材料完成。",
             "PDF缺少已解析正文或图表处理产物时。"),
    ToolSpec("generate_paper_notes", "利用已有逐页正文和辅助图表描述生成、合并带物理页引用的论文笔记并衔接索引。",
             (ToolParam("material_id", "材料 id"),),
             _STAGE_BOUNDARY + "需要parse_document已完成和可靠逐页正文；不重新解析PDF或调用VLM。"
             "正文和明确数据优先，图表描述仅辅助；草稿分批保存，只补缺失批次；每条引用页码由程序查来源。"
             "覆盖表示物理页输入已处理，不代表每页均有笔记或所有事实已收录。只缺索引时只补索引，不重新生成正文。",
             "PDF输入已就绪而缺少最终笔记，或需续做草稿/合并/索引时。"),
)
STAGE_TOOL_SPECS = (*VIDEO_TOOL_SPECS, *PAPER_TOOL_SPECS)
TOOL_SPECS = (*TOOL_SPECS, *STAGE_TOOL_SPECS)
BASE_TOOL_NAMES = ("list_materials", "get_note", "ask_user", "search_notes")
TOOL_GROUPS = {
    "video-notes": ("视频转写、分段、画面理解、笔记生成与原文核对", (*tuple(s.name for s in VIDEO_TOOL_SPECS), "read_source")),
    "knowledge": ("已有笔记证据检索与原文核对", ("search_notes", "read_source")),
    "paper-notes": ("论文正文解析、图表理解、笔记整理与原文核对", (*tuple(s.name for s in PAPER_TOOL_SPECS), "read_source")),
}
LOAD_TOOLS_SPEC = ToolSpec(
    "load_tools", "按需查询已登记工具组，或加载指定组的完整说明、参数及当前任务调用绑定。",
    (ToolParam("group", "可选工具组名，来自 Skill 方法或本工具返回的目录；省略时只列组名称和用途，不是 Server 地址或文件路径", required=False),),
    "查询目录不加载工具；加载能力不执行业务、不授予处理/写入权限；失败不激活，重复加载去重；未接入组明确返回不可用。",
    "按 Skill 方法或当前任务需要加载能力时；未知组名可省略 group 按需查询目录。",
)


def spec_names(specs: Iterable[ToolSpec] = TOOL_SPECS) -> tuple[str, ...]:
    """按声明顺序取出工具名，供测试与注册表核对名单。"""
    return tuple(s.name for s in specs)
