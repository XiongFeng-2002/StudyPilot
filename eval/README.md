# 评测与离线检查

这里提供只读检查与评测辅助工具，不是统一的质量榜单，也不自动调用模型、下载材料或生成回答。检查脚本只读取调用者提供的离线数据库、已保存产物和人工复核记录。

仓库**不包含**原始视频、论文、模型请求日志、评测数据库或历史人工复核结果。没有这些本地证据时，可以阅读工具和格式，但不能复现某项历史得分，也不能把场景定义当作已验证结果。

## 场景

[scenarios.json](scenarios.json) 定义 20 个任务场景，覆盖 4 份逻辑材料：2 份视频、2 篇文本 PDF，并记录标题、来源链接、原始文件哈希与参考时间/物理页锚点。

- 20 个任务复用 4 份材料，不是 20 份独立材料；原始材料不随仓库分发。
- 参考定位不是唯一允许的引用位置，不按固定条目 ID 或固定答案措辞打分。
- 评测读取的是已保存产物，不代表重新检测 ASR、PDF 解析或模型生成准确率。

## 输出检查：`eval.output_checks`

准备两个输入文件：

1. **绑定文件**：把逻辑材料名映射到自己的离线 SQLite 数据库和 `material_id`。[bindings.example.json](bindings.example.json) 只是格式模板，路径和 ID 要替换成你自己的只读副本。
2. **输出文件**：调用者记录实际模型回答和结构化引用。格式为 JSON 数组，每条对应一次真实任务，例如：

```json
[
  {
    "scenario_id": "zh-01",
    "text": "实际回复正文…… [材料1/第2页]",
    "citations": [{"material": "paper_zh", "material_id": 1, "page": 2}]
  }
]
```

运行（输出目录 `var/` 已被忽略）：

```powershell
.venv\Scripts\python.exe -B -X utf8 -m eval.output_checks --bindings .\path\to\bindings.json --outputs .\path\to\outputs.json --report var\eval-run\report.json
```

默认要求清单全部 20 项；缺少项会记录为错误而不是静默跳过。可用 `--cases` 子集试跑，报告会标记范围。报告是新建文件，不覆盖历史输入。

主要指标：

- `citation_location`：程序核验引用标签确实出现在正文中、属于实际返回的材料/笔记/原文位置，且来源快照一致。**它不是内容正确率。**
- `numbers_formulas`：人工核对数字、公式、单位、条件与对象归属。
- `grounding`：人工核对结论是否有原文支持，包含是否加入无依据推断。

可另提供人工复核 JSON 数组并以 `--reviews` 传入。未复核、只复核部分或证据哈希已变化的项目保持 `pending`，不会自动算通过。模板字段和完整说明可直接查看 `eval/output_checks.py` 或其 docstring。

## 过程检查：`eval.process_checks`

该脚本消费实际保存的任务轨迹与离线数据库，检查工具选择、证据是否不足、降级、澄清和可读性等过程维度，不重跑任务。

`runs.json` 将每个场景绑定到数据库和真实 `task_id`，格式示例：

```json
[
  {
    "scenario_id": "zh-01",
    "db": "run.sqlite",
    "task_id": "replace-with-real-task-id",
    "expectations": {
      "clarification_required": false,
      "insufficient_evidence": false,
      "degradation_required": false
    },
    "evidence_gap": {"category": "none"}
  }
]
```

```powershell
.venv\Scripts\python.exe -B -X utf8 -m eval.process_checks --runs .\path\to\runs.json --report var\eval-run\process-report.json
```

`tool_choice`、`clarification`、`insufficient_evidence`、`degradation`、`readability` 等语义结论需要人工复核或标注；程序负责结构检查、轨迹回放和统计，不把模型自评当作人工结论。

## 评分辅助：`eval.judge_checks`

[judge_prompt.md](judge_prompt.md) 是一份版本化评分标准，`eval.judge_checks` 只做离线样本校验、人工/模型评分一致性统计和报告。它不会自行调用 judge 模型，也不证明评分标准已经校准。合成样例测试只能验证算术与格式，不能冒充真实任务表现。

## 实验辅助：`eval.experiments`

`eval.experiments` 提供检索、ASR 片长和 VLM 批量对比的辅助函数；真实实验需要调用者显式注入服务回调并自行确认外发范围、费用与数据权限。函数不会读取 `.env`、发网络请求或修改生产配置。带 `--output` 的 CLI 只读取已有实验目录和报告，不执行付费实验。

## 边界

- 自动引用校验不等于事实正确率，人工 `grounding` 也不等于独立盲评。
- 某次本地任务通过，不代表任意模型、任意材料、最新版依赖或未测试平台都能成功；仓库不提供“首答成功率”“参数最优”或“已完成独立校准”的结论。
- 复现实验前请先确认自己有权处理相关原始材料，并保留所用版本、提示词哈希、复核人和证据位置。
