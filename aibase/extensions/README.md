# 可选通用扩展

这些实现只依赖 `ai_base` 0.3.0 公共 API，不承诺永久 ABI 稳定。Runtime 不加载、不扫描、也不自动注册任何扩展；应用须显式调用 `register_*`。内容 IO 使用 files adapter 的 `read_workspace_text`、`write_workspace_text`、`remove_workspace_path`，固定父目录 fd，防止路径检查后被符号链接替换。`workspace_path` 仅供扫描/显示。read/write 拒绝所有符号链接，delete 只删链接本身。目录枚举不是竞态安全快照，也不提供并发 replace 事务。这里没有重复定义存储或模型接口。

- `workspace.cpp`：`read/list/grep` 默认只读；仅 `allow_edits=true` 增加 `write/replace/delete`。编辑工具永远 `requires_approval=true`，审批由 Runtime 在调用 handler 前执行；直接调用 `Tool::execute` 的应用必须自己落实审批。兼容旧 `read_file/list_files/search_text/write_file/replace_text/delete_path` 别名。文本文件上限 8 MiB；内联/流式默认 64 KiB，总收集预算取 ToolContext 配置（无 ArtifactStore 时默认也是 64 KiB，有显式存储时默认 8 MiB）；grep 最多收集 5000 个非隐藏普通文件，不跟随扫描中发现的符号链接。超大文件 grep 跳过；read/replace 明确报错。
- `register_shell_tool`：注册 `bash`，别名 `shell`；执行 `/bin/sh -c`，永远审批。不包含旧 shell 命令白名单。
- `register_ask_tool`：注册 `ask`，通过 `ToolContext.callbacks.ask` 询问 1–3 个问题，不保存计划或会话。无回调、无答案、取消均返回显式错误。
- `process.cpp`：直接 `execv` 外部工具，不经过 shell、不查 PATH；外部工具 stdin 是参数 JSON，stdout/stderr 合并，退出码决定 `is_error`。shell 模式仅供显式的 shell 扩展。继承环境和启动用户权限、使用 `ToolContext.cwd`，**不是 sandbox**。stdin/out 非阻塞 poll 多路；stdin 用 socketpair + `MSG_NOSIGNAL`，不改变宿主 SIGPIPE 策略。超时、取消、输出超限或回调异常杀整个进程组并回收直接子进程；用 waitid(WNOWAIT) 观察退出，清理完才 reap，避免等待后代输出时 PID/PGID 被复用。宿主须保留子进程回收所有权：拒绝 `SIGCHLD=SIG_IGN` / `SA_NOCLDWAIT`，不改宿主信号策略，其他线程不能抢先 reap；外部程序不得自行 setsid/脱离进程组。输入上限 8 MiB，完整输出收集受 `context.max_total_output_bytes` 限制，流式可见量另受 `max_output_bytes` 限制；刚好达到总限额仍合法，观察到额外字节才停止并返回错误/截断。超时、取消、超量或信号结束的副作用可能未知，Runtime 会停止而非自动重跑。
- `packages.cpp`：显式目录扫描，缺失目录是配置错误。注册是事务性的，任一启用包无效或同名/别名冲突均抛异常，不留下部分注册。只有普通 `.disabled` 文件可显式禁用包。

## 输出、产物与 native 边界

Runtime 默认内联/流式输出 64 KiB；只有显式注入 `RunOptions.artifact_store` 才默认总收集 8 MiB，否则总量仍为 64 KiB。内联耗尽不会提前停止 process 的完整收集；超过内联但未超过总预算且未先被截断的结果可保存为 artifact。超过总预算不承诺完整产物，存储失败 blocked 且保留实际动作结果，不重跑工具。core 不隐式创建产物文件。

`FileArtifactStore(root)` 单件最大 8 MiB、read 页最大 64 KiB，offset/limit 按字节。显式 `register_artifact_tool(registry, store)` 注册只读 `artifact`（id、offset、limit）；CLI `--artifact-dir DIR` 同时接线存储与 reader。store 生命周期须覆盖工具使用，私有文件采用0600、fd-safe原子写，页预算不是总磁盘配额。

native handler 只能协作 `context.check()` / `context.output`；同步 C++ 线程不能强杀，返回后超时会 blocked 并保存 actual result。过程输出限制不是任意 handler 内存隔离；同步回调必须快速、不阻塞。工具默认 side_effects=true，可信只读能力才显式 false。执行状态看 ToolResult 与 typed 本地 `_runtime` 元数据，不解析输出里的 error/execution_uncertain 字段；失败、非零退出、空成功、截断/artifact 通过 content envelope 对模型可见，小非空成功保留原文。详见 [可靠性说明](../docs/RELIABILITY.md)。

## 外部工具 manifest

目录布局：`<directory>/<id>/tool.json` 和 `<directory>/<id>/run`。

```json
{
  "name": "report_gate",
  "description": "Check a report against explicit thresholds.",
  "command": "run",
  "approval": "always",
  "parameters": {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": false
  }
}
```

这五个字段均必填，不允许未知 manifest 字段。`command` 必须是包根部普通可执行文件名，禁止绝对路径、子目录、`..`、NUL 或符号链接。工具名/目录名必须满足公共 `valid_name`。支持的 schema 关键字：`type/properties/required/additionalProperties/items/enum/minimum/maximum/minLength/maxLength/minItems/maxItems/description/title/default`，每层 object 要有 properties 和 additionalProperties=false，array 要有 items。不支持的 schema、错误类型、倒置边界均报错。执行时仍再次验证参数。

`approval` 只能是 `always/never`。**never 只可用于应用开发者已审计、明确可信的代码**，不会把工具变成只读、不会阻止网络、也不会隔离文件访问。传入注册目录本身就是应用装配者的信任决定，不能让模型挑选扩展目录。

## Skill

目录布局：`<directory>/<id>/SKILL.md`，带 frontmatter `description:`。返回值是排序后的 skill 描述索引 prompt，应由应用明确加入 system prompt。`skill({"name":"id"})` 读说明，`skill_resource({"name":"id","path":"references/example.md"})` 读包内文本资源。禁止绝对路径、`..`、NUL 和路径上任何符号链接（包括仍指向包内的链接），不会自动运行 scripts。读取上限略小于 64 KiB，超大资源显式报错。

包根及祖先也拒绝符号链接；每次执行/读取重新检查路径，并通过逐级 openat(O_NOFOLLOW) 固定目录/文件描述符，避免检查后换成符号链接再越界。读取用固定的 `/proc/self/fd` 路径调用公共 read_text；直接执行也固定 executable fd，并仅在 fork 后的子进程清除其 CLOEXEC，使脚本解释器可读。需要 Linux `/proc`。因此脚本的 `$0` 可能是 `/proc/self/fd/N`，不要用 dirname($0) 猜资源目录；应显式传递工作区资源路径，或自行解析该 fd 的真实目标。注册目录及代码仍必须由可信用户控制；这不验证代码签名、不隔离权限，也不是 OS sandbox。对不可信脚本请在应用外使用容器/独立用户/OS sandbox。

## 编译与验证

系统 C++17/POSIX Linux 即可，无新增依赖：

```sh
g++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -Ivendor/nlohmann \
  -fsyntax-only extensions/workspace.cpp extensions/process.cpp extensions/packages.cpp \
  examples/ic-agent/ic_tools.cpp tests/extensions-test.cpp
```

`tests/extensions-test.cpp` 是独立 main；需把上述四个实现及项目 core/文件 adapter 实现链接后运行，或使用项目 build/check 脚本。可靠性和高层会话另有 `tests/reliability-test.cpp / tests/session-test.cpp`，当前测试编排见 [VALIDATION](../docs/VALIDATION.md)。涵盖显式注册、编辑审批、路径和精确编辑、ask、manifest 错误/同名原子性、资源越界/符号链接、双向 IO、SIGPIPE、非零退出、输出限额、超时/取消、异常回调和 IC 证据工具。测试不使用模型或网络，也不加载 provider/session。

manifest可额外声明 `"side_effects": false`（必须boolean，默认true），用于经审计的只读/安全结果工具；该标签独立于approval，传给进程监管，仅无副作用工具的中止可作为普通失败交回模型。
