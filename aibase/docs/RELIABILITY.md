# 0.3.0 可靠性与停止/恢复契约

以 `runtime.hpp / session.hpp`、core、adapter 和扩展实现为准。这里是通用运行能力，不是“任意异常后都能继续”的承诺。

## 入口与产品责任

| 入口 | 契约 |
|---|---|
| `Model::complete` | 原始一次请求，无 Agent 循环、隐式会话或通用重试；OpenAI adapter 本身也校验响应 |
| `complete_with_retry` | 公共安全单请求执行器：历史/响应校验、错误分类、有限重试，不执行工具 |
| `Runtime::run / resume / compact` | 通用工具循环与压缩，调用者持有历史，不接线存储 |
| `AgentSession` | 普通应用推荐的高层宿主：生命周期、历史校验、run/resume/compact、save/restore/lease、reconcile |

`RunOptions.auto_compact=true`，CLI 同样默认开启。应用只装配业务语义、模型连接和窗口、权限/审批、UI/回调及存储，不需要自己设计 loop、压缩或模型/工具异常恢复。模型/工具/存储对象必须活得比调用它们的会话长。

## 模型完成判定与重试

所有高层入口与 OpenAI adapter 使用 `validate_model_response`。缺失/空/未知 `finish_reason`、空成功、reasoning-only、畸形 assistant 或 native call 都不能当作成功。`content_filter` 可没有文本，这是明确拒绝，不是空成功。

| finish_reason | 行为 |
|---|---|
| `stop` | 非空答案完成；为兼容部分 OpenAI-compatible 服务，也允许完整 native 工具批次，仍须参数校验/审批 |
| `tool_calls` | 必须有完整 native 调用批次；执行注册的工具 |
| `length` | 普通文本为 `partial`；带工具调用则 `blocked / incomplete_tool_call`，不执行截断调用 |
| `content_filter` | `blocked / filtered`；即使文本为空也不重试、不执行工具 |

只执行 native `tool_calls`，不把答案里的文本标签升级为动作。错误分类为 `ModelErrorKind`；认证/权限、TLS、配置、取消、过滤不走普通瞬时重试。最多 `retry_attempts=3` 次尝试、初始 `retry_delay_ms=250` 指数退避；只有尚无 content/reasoning/tool-call 增量时才允许重试。已执行工具不重放。自定义 Model 应提供正确的 `finish_reason`、typed error 与增量事件。

## 有界循环

以下是每次显式 run/resume 的默认预算，不是跨所有续跑累计的永久配额：

| RunOptions | 默认 | 含义 |
|---|---:|---|
| `max_steps` | 32 | 主循环模型轮次；重试和摘要请求另有预算，不等同底层 HTTP 总次数 |
| `max_tool_calls` | 128 | 工具处理尝试，包含参数/未知工具/审批失败；未进入处理的取消/阻塞占位不计 |
| `max_consecutive_tool_errors` | 3 | 连续错误，成功会清零；SDK 中 0 可禁用 |
| `no_progress_limit` | 3 | 连续同一规范工具名 + 参数 + 结果，不靠 call ID 或新 artifact ID 判断；0 可禁用 |
| `max_compact_requests` | 32 | 一次 run 中所有摘要请求（含重试）共享预算；显式 compact 单独使用这一预算 |
| `keep_recent_tool_batches` | 2 | 尽量保留活跃轮次最近完整批次；放不下时纳入摘要，不删掉源 |

步数用尽为 `step_limit`；工具次数、连续错误、无进展限制为 `blocked`。合法轮询也可能重复，应由宿主配置预算，而非让模型不断自动 resume 绕开限制。

## 工具结果可见性与本地状态

`ToolResult` 的 `is_error / exit_code / truncated / artifact_id / execution_uncertain` 是明确类型，不从内容中出现 `error` 等词猜测。非零退出统一视为错误。小且非空的普通成功结果原样作为 tool content；失败、空成功、截断、artifact 或未知执行结果则用 JSON content envelope，模型能看到内容及状态。这些信息不只存在于 UI 事件。

历史中的 typed 本地 `_runtime` 元数据记录终止、blocked、continuation、execution_uncertain 与审计，发送 Provider 前去除。任意工具文本即便是 `{"error":true}` 或 `{"execution_uncertain":true}`，也不会自行改变本地生命周期。调用者不要把模型/工具输出提升为这类可信元数据。

## 活跃轮次压缩事务

- 预算包含历史和工具 Schema，采用字节估算，不是精确 tokenizer；默认 context 32768、reserve/max_tokens 4096。应用须提供实际模型窗口。
- 旧轮次和活跃单轮中可压缩的 assistant/tool 前缀都参与摘要；保留最近真实 user 的原文及保留批次的完整 call/result 配对。真实 user 本身过大不能靠静默缩短修复。
- 待摘要序列按 UTF-8 边界拆 chunk，每个来源片段都进入摘要请求，再有界分层合并；不存在只保留末尾、静默丢最老源的策略。摘要是有损模型生成，不保证事实/语义无损。
- 摘要请求不开放工具，必须返回非空、完整 `stop` 答案；length/filter、工具调用、超限摘要或不能合并都使事务失败。
- 临时历史插入 **assistant context-only 摘要**，不升为 system，也不伪装新真实用户指令；原始 system 保持其权限。
- 校验合法历史、缩减效果和下一请求 fit（包含工具 Schema），`compact_end` 消费成功、无取消后一次 commit。失败/回调拒绝保留压缩前历史，不截断摘要后勉强提交。
- 摘要重试消耗同一 32 次请求预算。普通 run 的估算超限可触发压缩；真实 Provider 的 typed `context_limit` 最多一次自动压缩再请求，须 auto_compact 开启且未有可观察增量。仍失败就停止。

`compact_end` 是准备提交的通知；CLI `cli_compact_end.ok` 还包括保存成功。摘要 usage 通过 compact_end 单列，`RunResult.usage` 聚合普通 Agent 请求，不冒充精确窗口占用。

## 输出、产物与执行监管

默认 `tool_output_limit=64 KiB` 为内联/流式可见上限。**未注入 ArtifactStore 时，总收集量也是 64 KiB**；注入后 `tool_output_total_limit` 默认 8 MiB。超过内联但未超过总预算且结果未先被截断时，Runtime 保存完整收集结果，返回内联摘录与 artifact_id。超过总预算只保留有界截断结果，不承诺完整产物；保存失败保留实际动作结果并 blocked，不以工具重跑弥补存储错误。

core 不隐式写文件。`FileArtifactStore` 是显式 adapter，单件上限 8 MiB、每次 read 页上限 64 KiB，offset/limit 按字节。需要模型能读产物时显式 `register_artifact_tool(registry, store)`；CLI `--artifact-dir` 同时注入存储并注册分页只读 `artifact` 工具。预算不是 C++ handler 的内存隔离或磁盘总配额。

`tool_timeout_seconds=600`：native handler 必须协作调用 `context.check()` / `context.output`。任意同步 C++ 线程不能安全强杀；handler 返回后发现超时会 `blocked / tool_timeout`，保留返回的 actual result 并标记错误/退出码，不伪造“没执行”。同步宿主回调也必须快速、不阻塞监管。

`run_process` 真正监管外部进程：非阻塞 IO、deadline、取消、总输出限额、异常时清理进程组并回收直接子进程。进程失败/信号终止后的副作用可能未知，不等于回滚。宿主必须保留子进程回收所有权，不能自动 reap：`SIGCHLD=SIG_IGN` 或 `SA_NOCLDWAIT` 会被拒绝；扩展不更改宿主信号策略，也不允许其他线程抢先回收其子进程。可信程序不能脱离进程组。两种执行方式都不是 OS sandbox。

## 停止结果与显式恢复

`RunResult` 和 `run_end / cli_run_end` 提供 `status / answer / error / steps / usage / finish_reason / error_code / resumable / tool_calls`。`partial` 不是 completed；`blocked` 不代表安全重跑。仅凭有一段答案或退出码不能宣布成功；存储接线时还须等高层保存结果。

`Runtime::resume` 不重复追加原 prompt、不重放已有工具结果。length 文本会添加有本地 continuation 标记的续写请求，保留前缀；高层仍重新校验 checkpoint。`AgentSession.resume` 还检查生命周期和 last_run。宿主根据 `resumable`、错误类型和权限决定是否调用，不能自动无限续跑；认证/TLS错误或 completed、过滤/预算阻塞并非安全续跑点。

### 未知副作用与可信人工核对

工具进入执行后抛错且 `side_effects=true`，或显式报告未知执行，停止为 `blocked / execution_uncertain`。`Tool.side_effects` 默认 true；只有可信、确实只读/幂等的能力才明确设 false。未知状态跨真实 user 轮次保留，不能靠新 prompt、compact、resume 洗掉。

可信宿主先通过外部证据确认实际结果，再调用 `reconcile_tool_result(history, id, confirmed)` 或 `AgentSession.reconcile(id, confirmed)`。此 API **不执行模型或工具**，保留原未知结果在本地审计中，用 host-confirmed content envelope 替换模型可见结果；AgentSession 还记录 reconciliations 并先保存再提交确认。它不是让模型自证成功，也不是 exactly-once 协议。

单 ID 必须在整份历史中唯一对应调用；跨批次复用 ID 时拒绝歧义，即使其中一个已确认。只可确认已有 execution-uncertain result，不能猜测未记录动作。其他未知结果或终止阻塞仍会阻止续跑。

### 崩溃、存储与迁移

`AgentSession` 和 CLI 执行前先保存 `state=running`。重启加载到 running 意味着可能发生了未记录副作用：prompt、compact、resume 都拒绝；AgentSession reconcile 也不能确认根本未记录的动作。**保留原记录用于审计，创建新 session**，应用自行核对外部业务状态，不能把未知动作猜成已确认。

高层 lease 获取失败不启动执行；保存失败不得报成功或标记 resumable（SDK 返回 persistence，CLI 保存失败同样失败）。自定义 SessionStore 默认 acquire 返回空 lease，不提供跨宿主协调；需要自行实现。FileSessionStore 使用私有目录、0600 文件/锁、fd-relative 无链接 IO、同目录临时文件 fsync + renameat + 父目录 fsync；load/save 同为 64 MiB 上限，本地 flock lease 保护同一会话，不是分布式事务或副作用回滚。

0.3.0 不承诺 CLI/SDK 文档完全互通或旧格式无损迁移。`AgentSession.restore` 要求合法历史、state 与 last_run；旧的无 lifecycle 文档拒绝，不猜 resume。CLI 可加载合法旧历史接收新 prompt，但没有可靠 last_run.resumable 时拒绝 resume。迁移应显式校验/接线，不能自动补出已完成或可恢复状态。

## 组合边界与预期错误

- `ToolError(message, exit_code, execution_uncertain)` 用于明确已知结果的预期失败；`ToolResult` 也可直接返回错误。普通参数/路径/old_text不匹配回给模型纠正；副作用handler进入后未知C++异常仍停止。文件adapter区分写入commit前错误与rename后失败，递归删除只有已经删过内容后失败才标不确定，不从错误文字猜状态。
- 已输出末尾assistant的精确文本与终止元数据是恢复锚点，压缩不得用摘要替代。仅单个partial/complete回答而没有可压缩旧内容时，compact返回false；放不下也拒绝，不能吞掉前缀或把完成变成可续跑。
- `resumable_history` 是统一合法checkpoint判定，不会运行模型；Session还检查durable lifecycle。`resumable=true` 表示可安全继续，不是无限自动重试指令。
- CLI JSONL的 `reconcile` 是可信宿主控制请求，不是模型工具。必须 `confirmed=true` 并提供唯一tool_call_id和实际观察到的content，可提供exit_code/is_error；返回cli_reconcile_end。不能确认一个未记录的running崩溃结果，不能把“准备重试”谎称“已经执行”。确认后仍需显式resume。
- 受监管进程的风险标签来自可信Tool.side_effects，并通过ToolContext传递。外部manifest可选boolean `side_effects`（默认true）；只有审计后的真正只读/可安全确认失败的工具才设false，approval=never不代表只读。不可信或可能修改状态的命令保持true。

- Optional usage异常不丢弃有效回答：非法计数或结构标accounting_incomplete，聚合溢出饱和并标accounting_overflow，不触发任务重放。合法length即便预算全用在thinking而没有最终文字，也返回partial/output_limit；仍不能把reasoning当最终答案。续答历史使用明确的预算耗尽占位说明，精确输出前缀为空时也不重复真实user请求。
