# StudyPilot

面向课程视频与论文材料的本地学习助手 Agent：把原始材料整理成带时间戳或物理页码来源的结构化笔记，再以笔记条目为证据检索、补查原文并生成带来源的回答。

> 这是单机、单用户的研究与工程实践项目，不是面向公网的多用户服务。模型和解析能力通过外部 API 接入，请先阅读下方的[隐私与安全边界](#隐私与安全边界)。

## 核心特点

- **一个主 Agent 自主选择工具**：不预先写死“先整理、再检索、再回答”的固定路线；根据用户目标、已有笔记、检索状态和工具结果决定下一步。
- **Skill 与工具按需加载**：默认只暴露基础工具与 Skill 的 `name`/`description`；确认需要后再加载完整方法、工具说明与工具组。加载能力不等于获得写操作授权。
- **三个 stdio MCP 服务拆分能力**：
  - `materials-mcp`：视频转写、分段、画面理解、PDF 解析及原文读取。
  - `notes-mcp`：视频笔记、论文笔记生成与派生索引维护。
  - `knowledge-mcp`：基于最终笔记的检索，返回证据与真实来源定位。
- **视频多模态链路**：优先在静音处切片并做 ASR；再按话题组织转写，段内抽帧、用 dHash 去重并分组交给 VLM 描述，最后生成结构化段笔记并合并。没有可用静音切点时按目标片长降级切分。
- **PDF 正文优先**：以 MinerU 为主解析正文与版面，失败时用 `pdfplumber` 保留文本并显式标注降级；图表描述仅作辅助。每条笔记保存实际选中的来源页，可跨页、可非连续，不把多页来源缩成一个页码。
- **可解释的混合检索**：最终笔记条目写入 SQLite FTS5/BM25 与独立 Chroma 集合；查询经 Chroma/BM25 两路召回、RRF 融合与 rerank。向量失败时退回 BM25，重排失败时保留 RRF 顺序，并在结果中说明降级。
- **来源约束**：主 Agent 判断证据是否足够，不足时可通过 `read_source` 回查已保存字幕或 PDF 逐页正文；最终回复中的引用标签必须来自本轮真实返回的证据，并在落盘前校验来源未变化。

## 工作方式

```text
Streamlit 工作台
      │
      ▼
Agent Runtime ── 上下文 / 动作校验 / 等待与恢复 / 引用校验
      │
      ├── materials-mcp ── 视频阶段、PDF 解析、read_source
      ├── notes-mcp ────── 笔记生成、BM25/Chroma 索引
      └── knowledge-mcp ── search_notes（Chroma + BM25 → RRF → rerank）
                              │
SQLite：材料、阶段产物、最终笔记、任务与轨迹等事实状态
Chroma：可重建的向量索引；BM25：SQLite FTS5 索引
```

更细的模块职责和关键不变量见 [架构说明](docs/ARCHITECTURE.md)。

## 环境要求

- 当前验证口径：**Windows x64、Python 3.12.9、PowerShell**。`pyproject.toml` 声明 Python ≥3.11，但尚未验证其他版本与平台。
- Python 依赖、`ffmpeg` 和 `ffprobe`；后者需在 `PATH` 中，用于本地媒体处理。
- 可选的真实服务配置：文本/VLM、Embedding/Rerank、ASR、PDF 解析。`.env.example` 给出 ModelScope、SiliconFlow 与 MinerU 的示例配置，服务商与模型可替换；请自行确认额度、价格与数据条款。

## 安装

在包含 `pyproject.toml` 的项目根目录执行：

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pip check
```

只运行应用可把 `.[dev]` 换成 `.`；开发依赖包含 pytest 与 Playwright。以下命令不必先激活虚拟环境。

## 配置

仅当 `.env` 不存在时从模板创建，避免覆盖已有密钥：

```powershell
if (-not (Test-Path -LiteralPath .env)) {
    Copy-Item -LiteralPath .env.example -Destination .env
}
```

| 配置组 | 用途 |
|---|---|
| `LLM_*` | 主 Agent、文本生成、VLM 画面与图表描述 |
| `KB_*` | Embedding、rerank、本机 Chroma 地址与检索参数 |
| `ASR_*` | 音频转写 |
| `PARSER_*` | MinerU PDF 解析 |
| `AGENT_*` | 上下文保留的近期轮次与单条结果预览字符数 |

- `.env` 已被忽略，**不要提交真实密钥**。`.env.example` 只包含占位值。
- 模板默认设置 `ANONYMIZED_TELEMETRY=false`，关闭 Chroma 的匿名遥测；Streamlit 使用统计也在项目主题配置中关闭。
- 如把 `*_BASE_URL` 指向远程服务，应使用可信 HTTPS 端点；不要把带 API Key 的请求发往明文 HTTP 第三方地址。
- 以 `python -m studypilot` 可检查配置读取及 `ffmpeg/ffprobe` 是否存在；这只做本地检查，不验证云服务额度或真实可用性。

## 启动

终端 A 启动本机 Chroma（默认 `127.0.0.1:8000`，数据在 `var/chroma`）：

```powershell
.venv\Scripts\python.exe -B -X utf8 -m studypilot chroma
```

终端 B 启动 Streamlit（默认仅监听本机 `127.0.0.1:8501`）：

```powershell
.venv\Scripts\python.exe -B -m streamlit run studypilot/ui/app.py --server.address 127.0.0.1 --server.port 8501 -- --db var/db/studypilot.sqlite
```

浏览器打开 `http://127.0.0.1:8501`。首次启动是空材料库；仓库不附带原始视频、论文、笔记数据库或演示密钥。

## 使用流程

1. 在界面中导入本地视频或有文本层的 PDF；导入只保存并探测材料，不等于生成笔记。
2. 让 Agent 整理笔记。涉及外部模型的长任务会先请求确认；确认后按阶段执行，已提交产物可复用，部分失败不会冒充完成。
3. 直接基于已有最终笔记提问。Agent 可选择 `get_note` 读完整条目、`search_notes` 找证据，或用 `read_source` 回看字幕/逐页原文。
4. 回答保留实际来源标签；材料证据不足时会说明范围与限制，而不是把检索成功当成问题已答全。
5. 需要重做或删除产物时，先通过界面明确确认。删除不可撤销；需要重建时按阶段重新生成。

界面中的“取消”是拒绝本次确认，不是中止已经执行的长任务。**本项目不是持久化调度器**：同一活跃会话内可等待并恢复原任务，但不提供持久化 Agent checkpoint，也不保证浏览器新会话或进程重启后自动继续原任务。

## MCP 与独立客户端

三个 MCP Server 都是 **stdio** 进程，由宿主按需启动，不是三个 HTTP 端口，也不是多个子 Agent。宿主需要携带可信的授权元数据才能执行写阶段；仅凭模型参数无法自授权。

挂载方式、工具清单、授权元数据格式与独立 SDK 客户端用法见 [MCP 本地挂载](docs/MCP挂载.md)。仓库提供轻量示例客户端 `scripts/mcp_client.py`，可直接列出工具、调用 `ping` 或读取已保存原文。

## 测试与评测

运行本地回归：

```powershell
.venv\Scripts\python.exe -B -X utf8 -m pytest -q
```

测试以合成模型响应、本机 SQLite/Chroma 和本地夹具为主，不应默认调用真实付费模型。完整运行需要可用的 `ffmpeg/ffprobe`、能启动本机子进程并创建临时目录/向量服务的环境。Playwright 浏览器如未安装，不应把相关 UI 测试失败误判为业务逻辑错误。

`eval/` 提供只读离线检查脚本，用于核对引用定位、过程轨迹和人工复核结果；20 个场景定义围绕 4 份本地材料组织，**不包含原始材料或真实模型输出，也不代表已公开可复现的质量分数**。格式、命令与限制见 [eval 说明](eval/README.md)。

## 项目结构

```text
studypilot/
  agent/        主 Agent 运行时、上下文、工具注册表、提示词
  mcp/          三个 stdio MCP Server 与客户端
  pipeline/     视频、论文解析及笔记生成
  kb/           BM25、Chroma、RRF、rerank、检索工具
  tools/        工具契约、读取器与阶段工具
  skills/       可执行方法（Markdown）
  storage/      SQLite 持久化、授权审计
  ui/           Streamlit 工作台
tests/          本地回归与集成测试
eval/           离线输出/过程检查、评分标准与实验辅助
scripts/        独立 MCP SDK 客户端及测试夹具辅助
docs/           架构说明与 MCP 挂载说明
```

## 隐私与安全边界

- **外部数据流**：启用真实服务后，材料正文/音频、转写文本、图表截图、问题与检索上下文会被发送到对应模型或解析服务，可能产生费用。只处理你拥有或获授权的材料，不要上传保密论文、内部录音或个人信息。
- **仅本机使用**：工作台没有登录与多用户权限体系；请保持 Streamlit 只绑定回环地址，不要暴露到公网或不受信任的网络。
- **模型不是事实保证**：引用校验只保证标签属于已返回证据且证据未变更，不证明每条概括在语义上一定正确；VLM 画面/图表描述也可能不完整，应回查原文或字幕。
- **明确未实现/不在范围**：扫描件 OCR、视频链接下载、网页抓取、自测题、多材料对比综述、引用帧展示；也没有多 Agent 协作或持久化 Agent checkpoint。普通跨材料检索问答不等于多材料综述。
- **不随仓库分发**：本地 `var/` 原始材料、数据库、轨迹、模型请求记录及历史验证记录不会出现在源码中。请在本地保留这些内容，不要强制加入 Git 或打包上传。

## 许可证

项目源码与文档采用 [MIT License](LICENSE)。第三方依赖和外部服务遵循各自许可证与条款；仓库不包含第三方论文原文、课程视频或演示数据。
