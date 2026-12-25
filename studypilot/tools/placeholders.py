"""五处未来能力的契约，不注册为 Agent/MCP 工具，不接入当前 UI。

各函数描述未来实现的要求，不代表能力已可用。
当前调用一律返回 incomplete / not_implemented，不校验或读取输入，不下载、生成或渲染。
后续实现时再补参数校验、权限和接线；现有产线及纯文本引用不依赖本模块。
"""

from collections.abc import Mapping, Sequence

from .contract import ToolResult


def _unimplemented(feature: str) -> ToolResult:
    return ToolResult.incomplete(f"{feature} 未实现，仅保留契约接口",
        {"state": "not_implemented", "feature": feature})


def fetch_link(url: str) -> ToolResult:
    """功能：
    用户给一个视频平台链接，系统自行取回材料。
    取回后走与本地视频完全相同的链路。
    输入约束：
    一个可公开访问的视频链接；不依赖平台登录态。
    输出约束：
    本地视频文件 + 元信息（标题、时长、来源）；与本地路径产出相同结构。
    预期行为：
    给 3 个不同平台的公开视频链接，能取回可播放的文件。
    取不回时给出明确错误，并提示改用本地上传。
    """
    return _unimplemented("fetch_link")


def fetch_article(url: str) -> ToolResult:
    """功能：
    用户给一个网页链接，抓取正文并接入现有链路，处理方式与 PDF 一致。
    输入约束：
    一个可公开访问的 URL；正文是中文或英文；不需要登录态。
    输出约束：
    正文纯文本（去掉导航、广告、页脚）。
    元信息：标题 / 作者 / 发布时间（缺则为空）。
    下游走与 PDF 完全相同的链路。
    预期行为：
    给定 5 个不同网站的页面，正文提取完整率 ≥ 90%。
    输出中不含导航栏、广告、评论区文字。
    元信息缺失时不报错，标注为空。
    """
    return _unimplemented("fetch_article")


def make_quiz(notes: Sequence[Mapping]) -> ToolResult:
    """功能：
    读已有笔记，生成自测题并给出答案。
    输入约束：
    一份或多份已生成的笔记。
    输出约束：
    每道题包含：题干、答案、出处定位。
    出处定位必须指向笔记里已存在的条目。
    预期行为：
    每道题的答案定位在笔记中真实存在（机器可校验）。
    题目不出现笔记之外的内容。
    生成 10 道题，人工抽查无事实性错误。
    """
    return _unimplemented("make_quiz")


def cross_material_review(materials: Sequence[Mapping]) -> ToolResult:
    """功能：
    对多篇材料做对比整理（概念对齐、观点异同、时间线）。
    输入约束：
    2 篇以上同类材料（论文 / 视频均可）。
    输出约束：
    对比结构：共同点 / 差异点 / 冲突观点。
    每一条都带各自材料的定位。
    预期行为：
    每条对比结论能在至少两份材料里找到出处。
    材料间说法冲突时全部列出，不替用户选。
    """
    return _unimplemented("cross_material_review")


def show_video_frames(frame_group: Mapping) -> ToolResult:
    """功能：
    在视频的引用区里，除了 ASR 转写文本，展示该条引用对应的画面帧，
    让用户不打开视频也知道“当时屏幕上是什么”。
    输入约束：
    一条引用对应的组（frame_groups）：组内 3–5 帧 + 组描述 + 组的时间区间。
    组必须落在同一话题内（由段内抽帧保证）。
    输出约束：
    展示形态待定：单张代表帧，或该组全部帧的缩略图条。
    若展示多帧，必须有可配置的展示上限。
    帧图像缺失或已清理时，引用区降级为纯文本，不报错。
    预期行为：
    取 3 个不同话题的引用，都能定位到对应的组。
    一组帧数超过展示上限时，行为明确（截断 / 折叠 / 只显示代表帧）。
    帧图像不存在时，引用区正常显示转写文本，不出现空白或报错。
    """
    return _unimplemented("show_video_frames")
