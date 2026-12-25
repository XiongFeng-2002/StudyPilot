# MCP 本地挂载

三个 Server 使用 stdio，由客户端创建子进程并持有连接，不监听 MCP 端口。Chroma 是独立本地数据库服务，不是第四个 MCP。

## 现行能力

| Server | 实际导出工具 |
|---|---|
| materials | ping、transcribe_video、segment_video、describe_video、parse_document、read_source |
| knowledge | ping、search_notes |
| notes | ping、generate_video_notes、generate_paper_notes、ensure_indexes |

视频探测已由普通 Python 接收流程完成；基础材料发现、get_note、Skill/工具加载和交互留在 StudyPilot 主流程，不会因挂载这些 Server 自动出现在其他客户端里。

## 启动配置

在项目根目录运行，只打印配置，不启动 Server、不读取材料、不调用模型：

```powershell
.venv\Scripts\python.exe -B -X utf8 scripts/mcp_client.py --db var\db\studypilot.sqlite --config
```

输出三个固定域的绝对 Python 路径、模块参数、数据库路径、cwd 和 PYTHONPATH，不输出继承的 API key 或完整环境变量。其他库通过 `--db` 显式绑定。这里是常见 `mcpServers` 配置结构；宿主格式不同时，按同样的 command/args/cwd/env 填写，不能据此声称已验证某个桌面应用。

客户端通常自行拉起子进程，不需要先在终端手动启动三个 Server。用于诊断的等价模块入口为：

```powershell
.venv\Scripts\python.exe -B -m studypilot.mcp.materials --db var\db\studypilot.sqlite
.venv\Scripts\python.exe -B -m studypilot.mcp.knowledge --db var\db\studypilot.sqlite
.venv\Scripts\python.exe -B -m studypilot.mcp.notes --db var\db\studypilot.sqlite
```

这些入口等待管道内的 MCP 请求，不会在终端显示一个 HTTP 页面。业务配置由 Server 从项目 `.env` 或宿主进程环境读取；stdout 用于协议，诊断走 stderr。不把密钥放进模型参数或工具结果。需要向量索引时另行启动配置一致的 `python -m studypilot chroma`，客户端不会偷偷启动或更换向量库。

## 独立 SDK 客户端

`scripts/mcp_client.py` 直接使用官方 SDK 的 ClientSession/stdio_client，不导入项目的 MCPClient、Agent 或注册表。默认列出工具并调用 ping：

```powershell
.venv\Scripts\python.exe -B -X utf8 scripts/mcp_client.py --db var\db\studypilot.sqlite --server materials
.venv\Scripts\python.exe -B -X utf8 scripts/mcp_client.py --db var\db\studypilot.sqlite --server knowledge
.venv\Scripts\python.exe -B -X utf8 scripts/mcp_client.py --db var\db\studypilot.sqlite --server notes
```

读取已知材料的已有字幕，不转写、不调用 VLM：

```powershell
.venv\Scripts\python.exe -B -X utf8 scripts/mcp_client.py --db var\db\studypilot.sqlite --server materials --tool read_source --arguments '{"material_id":1,"start_ms":0,"end_ms":1000}'
```

上例的 ID/范围需要替换为本库的真实值，不是材料定位功能。输出是工具目录及原 MCP 结果，既可能包含 structuredContent，也可能以文本块承载 JSON；传输成功或进程返回 0 不代表业务 outcome=ok。search_notes仅调用查询向量/重排服务，不调用文本生成模型；处理阶段也可能调用外部服务并消耗额度，ping/发现不调用模型。脚本不是新业务入口、自动评测器或失败重试器。

## 写操作授权

普通外部客户端可读取已有原文、调用材料问答；处理阶段必须由可信宿主明确确认后提供 `meta.studypilot`，模型参数仍只有 material_id。例如某一新任务只确认转写时，宿主构造：

```json
{
  "studypilot": {
    "task_id": "<本次新任务ID>",
    "material_id": 123,
    "operations": ["transcribe_video"],
    "generation": 0
  }
}
```

task_id、材料/阶段范围与当前 generation 必须由可信程序读取本库并绑定用户本次确认，不从模型输出推断。上面只是字段形态，不能当成实际授权；脚本的 `--meta` 仅供可信宿主/开发者发送该协议数据，不会代替确认、恢复旧权限或生成授权令牌。

宿主原生的“批准调用工具”按钮不必然携带这些元数据；未接入该边界时，处理调用会被明确拒绝，而不是为了兼容放宽审批。阶段取得材料锁后再次核验代次；重做后旧授权失效。load_skill/load_tools 不授权。ensure_indexes 仅供可信查询链路修复已提交最终笔记的派生索引，不是模型可借用的免审批生成入口。这是可信本机 stdio 边界，不是多用户鉴权。

## 连接与故障

- 主流程的同一 MCPClient 复用已初始化的 Server 会话；不同域不共用一个会话。knowledge-mcp 的 notes 补建连接惰性启动，在 Server 生命周期内复用，退出时关闭。
- 未配置域、启动命令失效、初始化失败和中途断开返回可读错误，不伪装成“材料未命中”。无效结果也不当作空数据。
- 不自动重连、重试或重放工具。请求发出后断线、预算耗尽或返回值损坏，执行状态可能未知，应先核对持久产物。
- 显式关闭旧客户端并新建，或由宿主重启挂载，建立的是新连接；不重放旧调用，不恢复处理授权。不引入后台重连器、心跳调度器或连接池框架。

## 验证范围

仓库中的独立 SDK 客户端示例与自动化测试用于核对 stdio 工具发现、业务返回、授权拒绝、连接复用和退出清理。它们不等于在 Claude Desktop 等原生应用中完成配置，也不等于真实模型效果验证。外部宿主应按其文档接入 stdio Server，并确认是否支持传递本页所述的 `meta.studypilot` 可信授权数据。
