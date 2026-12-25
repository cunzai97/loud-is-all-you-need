# 架构与扩展边界（0.3.0）

这是 AI Runtime + SDK + 最小 CLI，不是自带全部工具的聊天/编码产品。core 不认识业务、不扫描配置、不自动加载领域工具/工程指令，也不要求文件存储或终端。新应用只装配业务语义、模型连接/窗口、权限、UI 和存储，通用 loop、压缩与有限恢复不下放给每个产品重造。

## 依赖方向

```text
CLI / 产品示例 -> 可选 extensions -> adapters -> core
                     IC 工具例子 -> files adapter + core
                               core -> vendored JSON + C++17/POSIX 基础
                    OpenAI adapter -> vendored cpp-httplib + static OpenSSL + embedded public CA
```

四个静态库：`ai_base_core / ai_base_adapters / ai_base_http / ai_base_extensions`。HTTP 与 core 分开，fake Model 不依赖网络。没有 core → CLI/extensions/IC 的反向依赖。公共头文件为 `runtime.hpp / session.hpp / adapters.hpp / extensions.hpp`；JSON 是消息/Schema/存储边界，不另造序列化系统。

## 模型接口与统一执行器

`Model::complete` 是原始一次请求，返回 assistant message、usage、finish_reason，不执行工具、不隐式加载会话。`complete_with_retry` 是公共安全单请求包装：校验历史和响应、分类 ModelError、输出前有限重试。`Runtime`、摘要执行和 OpenAI adapter 共享响应终止校验，不依赖各应用复制防线。

缺失/空/未知 finish_reason、空成功、reasoning-only、畸形调用拒绝。文本 length 返回 partial，filter 返回 blocked；带调用的 length/filter 不执行工具并补齐拒绝 result。stop 允许普通最终答案，也兼容完整 native 工具批次，仍执行参数/审批防线。详细状态见 [可靠性说明](RELIABILITY.md)。

OpenAI HTTP(S) adapter 支持 SSE/非流 JSON、多个交错 native tool_calls、常见 reasoning 字段、usage、取消和请求 deadline。`extra_body` 可补 response_format 等上游字段，但不能覆盖 messages/tools/model/stream 等契约。Provider 的 context-limit/认证/过滤等错误由 adapter 分类为 typed ModelError；非标准协议须显式适配。没有 legacy text-to-tool fallback，不猜累计参数与标准 delta 的含义，不宣称所有公网模型兼容。

## 工具注册与执行

`Tool` 集中提供 name、description、parameters、execute、requires_approval、aliases、validate 和 side_effects。注册时拒绝名称/别名冲突，不能替换已注册工具。默认要求审批且可能有副作用；可信只读/幂等能力才显式设 side_effects=false，免审批本身不是这个声明。

```text
完整 native tool_call
  -> 工具处理预算、名称查找、参数 Schema + 自定义 validate
  -> tool_start、宿主审批（无回调拒绝）、取消检查
  -> execute(ToolContext)
  -> 有界输出/可选 artifact、模型可见 content envelope
  -> tool_result + 配对历史、错误/无进展/未知执行停止检查
```

`ToolResult` 明确 content/is_error/exit_code/truncated/artifact_id/execution_uncertain，不解析输出中的 error 词或同名 JSON 字段猜执行状态。非零退出为错误；小且非空的普通成功结果原文保留，其他结果用 content envelope 让模型看见状态。typed 本地 `_runtime` 元数据控制 checkpoint，发送 Provider 前去除，不能让不可信工具内容伪造它。

`ToolContext.check/output` 是 native 协作取消/超时，非强杀 C++ 线程。返回后超时 blocked，保留 actual result。进程扩展另有真实进程监管，两者都不是 OS sandbox；直接 `Tool.execute` 绕过 Runtime 审批，调用方承担全部策略。

默认内联/流式 64 KiB；只有显式注入 ArtifactStore 才默认总收集 8 MiB，否则总量也是 64 KiB，无隐式写文件。FileArtifactStore 单件 8 MiB、页 64 KiB，分页工具需显式 register_artifact_tool；CLI artifact-dir 同时接线。超过总限额不是完整产物保留。

### Schema 子集

core 支持 type（含类型数组）、properties、required、additionalProperties（bool）、items、enum、const、minimum/maximum、exclusiveMinimum/exclusiveMaximum、minLength/maxLength、minItems/maxItems，以及 description/title/default/$schema 注释字段。字符串长度按 UTF-8 code point 估算；数值范围使用 double，超出精确整数范围的业务应自定义 validate。

不支持 `$ref`、组合 Schema、pattern、format、schema-valued additionalProperties；注册时拒绝，不假装完整 JSON Schema。进程 manifest 用更严格子集，见 [扩展文档](../extensions/README.md)。业务权限/路径/语义仍须 handler 校验。

## Runtime 与高层 Session

`Runtime` 持有 Model/ToolRegistry 引用，调用者持有历史。`run` 接收新 prompt；`resume` 只继续安全 checkpoint，不重复原 prompt/工具副作用。RunResult 区分 completed/cancelled/step_limit/failed/partial/blocked，携带 error_code、finish_reason、resumable 和 tool_calls。宿主显式决定是否续跑，不自动循环 resume。

默认主模型轮次 max_steps=32、工具处理尝试128、连续错误3、连续相同调用/结果3（后两项 SDK 可用0禁用）。重试最多3次，仅限可重试且未产生增量的模型请求；摘要实际请求含重试共享32次预算。工具预算/未知副作用耗尽就停止，不重放动作。

`AgentSession` 是可选高层宿主，属于 core，不要求 adapter 或隐式存储。它接线 run/resume/compact/restore/reconcile/snapshot，管理生命周期、合法部分历史和 lease/save，普通应用优先用它而非重写 CLI。并发/同步回调重入快速拒绝；不把任意异常转成可恢复成功。

## 压缩与 context-limit 恢复

默认 auto_compact=true；预算含工具 Schema，采用字节估算而非精确 tokenizer。可总结旧轮次和活跃单轮前缀，优先保留最近2个完整批次及最近真实 user 原文。被移出保留区的全部源进入 UTF-8 chunk 摘要与分层合并，不静默删除最老源；摘要本身仍是有损模型输出。

摘要无工具，拒绝 length/filter、空/过大摘要、不能合并。生成的摘要作为 assistant context-only，不升 system、不伪造新用户指令。临时历史必须保持 call/result 配对、缩减且 fit；compact_end 消费成功并检查取消后才单次 commit。失败保持压缩前历史。真实 Provider 的 typed context_limit 可在无增量、auto_compact 开启时最多一次压缩后再请求，不无限自恢复。

## 事件与线程契约

核心事件包括 run_start/user_message、模型 content_delta/thinking_delta/tool_call_delta、assistant_message、tool_start/tool_update/tool_result/tool_deadline、retry、compact_start/compact_request/compact_end、run_end。模型增量用 text，工具增量用 content_delta，工具事件按 id 关联。CLI 另有 cli_run_start/cli_run_end、cli_compact_end、session、approval_request/ask_request。

- event=false 或回调异常锁存停止，后续工具不会执行；已入历史的批次仍补齐未执行 call 的错误/取消 result，保留实际已完成结果。
- output 拒绝会中断 handler；自定义 handler 不能吞掉中断后继续副作用。同步回调须快速、不阻塞。
- event/approve/ask/output 同步；cancelled 还可被 HTTP watcher 并发轮询，必须线程安全。
- 宿主不可并发修改 messages、运行期修改 registry/配置、递归调用同一 Runtime 或销毁 model/registry。AgentSession 的保护不使共享模型/registry自动可变且线程安全。
- 每次 HTTP(S) 请求拥有独立 client/state，usage 降级用局部配置。TLS 取消固定 dup socket + shutdown，不竞争 SSL 对象或握手锁；请求线程 SIGPIPE 屏蔽覆盖 client 析构后恢复，不改宿主全局信号策略。
- 外部 process executor 要有子进程回收所有权，拒绝 SIGCHLD=SIG_IGN/SA_NOCLDWAIT，不改变宿主策略，其他线程不能抢先 reap。

compact_end 是准备提交通知；CLI cli_compact_end 才包含保存结果。摘要 usage 单列，RunResult.usage 为普通 Agent 请求聚合。

## 存储、崩溃与人工核对

SessionStore 是注入接口；Runtime 不调用它，AgentSession/CLI 才接线。FileSessionStore 用0600同目录临时文件、fd-relative openat(O_NOFOLLOW)、fsync/renameat/父目录fsync，load/save 同限64MiB；本地 flock lease 拒绝冲突。自定义 store 默认 acquire 不提供跨宿主协调，需宿主实现；无 compare-and-swap/分布式 exactly-once。

执行前持久化 running。恢复到 running 表示崩溃后的动作未知，不能用新 prompt/compact/resume 洗掉，只能新 session；未记录动作不能猜成已确认。lease/save 失败不得宣布执行成功或可恢复。

已记录的 execution_uncertain 工具结果可由可信宿主核对后 reconcile_tool_result / AgentSession.reconcile。它仅更新确认和审计，绝不执行工具；单 ID 在整份历史不唯一则拒绝。未知结果跨真实 user 轮次阻止继续，不能靠压缩消失。

SDK restore 要求 state/last_run，拒绝旧无 lifecycle 文档。CLI 可加载合法旧历史接收新 prompt，不猜旧记录 resume；CLI 与 SDK 格式迁移不承诺完全互通。

## 工作区 IO 与 HTTPS

files adapter 逐级固定 root/parent fd。读写拒绝所有链接；delete 用 fstatat/unlinkat 只删链接本身。workspace_path 仅扫描/显示，不是内容授权。目录枚举非竞态安全快照；不防同权限进程改文件、移动固定目录、硬链接/mount，不提供并发 replace 事务。强边界须 OS 隔离。

TLS 仅属 adapter。包内 OpenSSL3.5.9 静态构建，no-shared/module/dso/engine/autoload-config，无系统 libssl/provider 模块运行依赖。内置 Mozilla 公开根，显式 ca_file 替换而非合并；验证链/域名/有效期，无 insecure/重定向/失败降级。DNS 不保证硬实时取消。来源、许可与更新见 [HTTPS](HTTPS.md)。

## 不默认引入

Web/TUI、服务发现、后台任务、MCP、长期记忆、向量数据库、多 Agent 编排、动态库插件、自动安装、云 telemetry 或账号管理。实际业务需求先做可选 adapter/extension，不扩大默认内核。完整可靠性边界见 [RELIABILITY](RELIABILITY.md)。
