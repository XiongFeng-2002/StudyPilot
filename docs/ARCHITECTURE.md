# 架构说明

本文只说明当前实现的结构与边界，不把设计意图当成质量结论。入口和配置见 [README](../README.md)。

## 总览

StudyPilot 是单主 Agent 的本地学习工作台。SQLite 保存材料、阶段产物、最终笔记、任务轨迹等事实状态；Chroma 与 FTS5/BM25 是根据最终笔记构建、可重建的派生索引。

```text
用户 → Streamlit 工作台 → AgentRuntime
                              │ 每轮只接受一个 JSON 动作
                              ├─ reply / 引用校验
                              └─ tool → ToolRegistry
                                         ├─ 本地读工具 / 确认与阶段工具
                                         └─ MCPClient
                                              ├─ materials-mcp
                                              ├─ notes-mcp
                                              └─ knowledge-mcp
```

## 主 Agent 与工具

- `studypilot/agent/runtime.py`：调用模型、解析动作、执行工具、记录上下文、处理用户/后台等待与恢复。模型动作在执行前校验结构，非法参数不能传给工具实现。单任务有默认最大轮数和有效执行时间预算；超时/触顶会保留已有进度并停止继续调用。
- `studypilot/agent/registry.py`：工具分基础工具和工具组。`load_tools(group)` 只激活声明的方法与说明，不执行操作、不授予处理权限；错误和缺失实现返回明确未完成。
- `studypilot/skills/loader.py`：Skill 是带版本号的 Markdown 方法。默认只把名称和描述放入上下文，调用 `load_skill(name)` 才返回正文。
- `studypilot/agent/prompt.py` 与 `studypilot/agent/prompts/system.json`：版本化系统规则与上下文拼装。输入材料与工具结果被视为数据，不能被提升为系统指令。
- `studypilot/tools/contract.py`：工具可见声明与统一返回形态；工具返回结构化结果或明确错误/降级，不把失败伪装为空结果。

工具加载与执行授权分离。写阶段只有可信宿主在确认后通过 MCP 元数据传递任务、材料、操作和代次；模型可见的参数只有材料 ID。具体字段与安全边界见 [MCP 本地挂载](MCP挂载.md)。

## 检索与最终回答

- 主 Agent 可随时用 `search_notes` 查已有最终笔记；它常驻工具清单，经 `knowledge-mcp` 调用知识库检索。
- `studypilot/kb/retrieval.py` 对问题做 Chroma 语义召回与 BM25 词法召回，用 RRF 融合候选再交给 rerank 模型重排。向量分支不可用时退回 BM25；重排失败时保留 RRF 顺序；降级写进结构化结果。
- `studypilot/kb/search.py` 仅返回实际命中的笔记证据预览、来源定位和覆盖/降级状态，不生成答案，也不判断“问题是否已经答全”。
- 主 Agent 结合目标决定是直接依据已有证据回答、读取更多最终笔记，还是通过 `read_source` 回查原文。引用校验检查标签属于本轮返回的证据，并核对笔记或原文未发生变化；它是来源一致性校验，不是语义事实裁判。

## 视频阶段

视频由 `materials-mcp` 与 `notes-mcp` 分阶段处理，默认入口不是历史整线脚本。

1. `pipeline/video/asr.py`：优先按静音检测结果切片，目标片长约 20 分钟；无合适静音切点时按时长降级切分。逐片转写，保留带全局时间偏移的字幕，已完成片段可复用。
2. `pipeline/video/segment.py`：用模型把连续转写组织为话题段，要求覆盖全部转写且区间连续，失败时显式降级为等分计划。
3. `pipeline/video/frames.py` 与 `describe.py`：段内按间隔抽帧、dHash 去重、分组后交给 VLM 生成画面描述；缺失描述保留标记，不补造。
4. `pipeline/video/orchestrate.py` 与 `pipeline/notes.py`：段摘要与最终笔记分阶段保存，只有完整提交的最终笔记才成为可检索/可交付产物，部分完成会被暴露。

## PDF 阶段

- `pipeline/pdf/parser.py`：优先调用 MinerU；在可降级错误下改用 `pdfplumber` 提取文本并标明 backend 与警告。扫描件/整页位图正文不在支持范围。
- `pipeline/pdf/document.py`：检查 PDF 结构，保存解析块和图表辅助描述；图表 VLM 描述与正文分开存储，不冒充原文。
- `pipeline/pdf/content.py` 与 `notes.py`：按阅读顺序与长度组织输入批次，生成草稿再合并。程序依据模型选中的 `source_ids` 计算每条笔记实际使用的物理页集合 `pages`；不根据页码猜测来源。
- `pipeline/pdf/source.py`：原文核对从已持久化的逐页解析结果恢复，不以合并段落、笔记或图表描述替代原文。
- `pipeline/pdf/citations.py` 与 `studypilot/citations.py`：来源恢复和统一引用标签。单个笔记可标一个或多个页，不连续来源不会写成连续页范围。

## 数据与恢复

- SQLite 是材料状态与发布结果的权威来源；Chroma / BM25 可在缺失或过期时补建，但检索不会用过期派生索引冒充最新结果。
- 阶段产物以已提交内容为完成依据；重复提交或失败恢复只补缺失单元，部分失败保留真实覆盖与警告。
- `var/` 保存运行数据库、上传副本、缓存与轨迹，已被 `.gitignore` 排除。公开仓库不附带其中任何材料或证据。
- 这是本地单用户运行时，不含公网鉴权、分布式调度、多 Agent 编排或持久化 Agent checkpoint。
