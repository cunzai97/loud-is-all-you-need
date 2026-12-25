# 薄 CLI

本目录只组装冻结公共 API：`OpenAIModel`、`Runtime`、`ToolRegistry`、`FileSessionStore` 和显式 extensions。没有 Web、旧 TUI、自动配置迁移或隐式工具发现。

## 使用

```sh
AI_BASE_URL=http://127.0.0.1:8080/v1 AI_BASE_MODEL=local ai-base 'Hello'
printf 'Explain this\nin two sentences\n' | ai-base
ai-base --cwd ./project --tools read-only
ai-base --session last
ai-base --jsonl --tools workspace
```

`--help` 列出全部参数。连接默认值沿用 `OpenAIConfig`。覆盖顺序为 CLI 参数 > `AI_BASE_URL` / `AI_BASE_MODEL` / `AI_BASE_CA_FILE`；key 仅接受 `AI_BASE_API_KEY`，故意不提供 `--api-key`。数据目录为 `--data-dir` > `AI_BASE_HOME` > `$HOME/.local/share/ai-base`。不读取旧配置、`.env` 或其他产品目录。`--system FILE` 是显式系统提示；其内容会进入模型消息并随会话保存，请勿放入密钥。

### HTTPS 与 CA

```sh
# 公网 HTTPS：使用二进制内置 Mozilla 公开根，不需要旁置 CA 文件
AI_BASE_URL=https://api.example.com/v1 ai-base 'Hello'
# 企业/测试私有 CA：显式信任 PEM 文件
ai-base --base-url https://model.example.internal/v1 --ca-file /path/to/company-ca.pem 'Hello'
# 三个示例也读取同一变量（没有 CLI 参数解析）
AI_BASE_URL=https://model.example.internal/v1 AI_BASE_CA_FILE=/path/to/company-ca.pem \
  ./bin/minimal-chat 'Hello'
```

原生 HTTPS 始终验证证书链、有效期与服务器域名/IP SAN；没有 `--insecure` 或跳过验证的入口。`--ca-file PATH` 优先于 `AI_BASE_CA_FILE`；空路径（包括显式 `--ca-file ''`）使用内置 Mozilla 公开根。非空路径指定的 PEM 根**替换**内置公开根，不合并；缺失、空文件、无有效 CA 或格式错误均报错，不回退到公开根。只给可信的 CA 文件；它改变信任边界，而不是客户端私钥/证书配置。适配器不跟随 HTTP/HTTPS 重定向，避免把 Bearer key 发给跳转目标。

HTTPS 与 HTTP 都可作为模型端点；明文 HTTP 仅用于可信本机/隔离网络，不要经不可信网络发送 key。只复制二进制即可使用内置公开根，不依赖系统 CA 路径或项目目录。CA 内容和 API key 不写入会话或配置；只有你主动放进 prompt/系统提示/工具结果的内容会按普通消息保存。

默认不注册任何工具。`--tools read-only` 注册只读工作区工具，`workspace` 加上需审批的写入/修改/删除工具；`--shell`、`--tool-dir`、`--skill-dir` 分别显式启用对应 extension。启用 extensions 时显式添加 `ask`。Shell/process 使用用户权限，**不是沙箱**；审批同意一次执行不等于安全隔离。

`--yes` 会在 stderr 警告，并对所有 `requires_approval` 能力返回同意，不能当作只批准某个工具。人类模式非 TTY 默认拒绝所有需审批工具，且不从 prompt 输入流读取审批/问答；问答需要 TTY 或 JSONL。`--yes` 不会自动回答 ask。

## 输入与输出

- 有位置参数：单次 prompt，stdin 留给 TTY 审批或问答。
- 人类非 TTY 且无位置参数：原样读取整个 stdin 为一次 prompt，保留空行、CR 和末尾换行，至多 2 MiB。
- 人类 TTY：逐行 REPL，支持 `/help /new /session /compact /exit`。`/session` 展示当前会话；恢复指定会话使用启动参数 `--session`。
- JSONL：每行一个 JSON 对象；stdout 仅 JSON 事件、stderr 仅诊断。`--jsonl --help` / `--version` 也输出 JSON 事件。

请求：

```json
{"type":"prompt","text":"hello"}
{"type":"compact"}
{"type":"new"}
{"type":"session"}
```

启动、新建和查询会发 `session`（id/cwd/version/message_count）。Run 前后发 `cli_run_start` / `cli_run_end`，后者带 status/answer/error/steps/usage；Runtime 原始事件未经修改转发，因此可能还有 Runtime 自己的 start/end 事件。压缩结束发 `cli_compact_end`。顶层错误发 `cli_error` 并退出 2。

审批/问答在**当前同步 run** 内进行：

```json
{"type":"approval_request","request_id":"cli-1","tool":"write","arguments":{"path":"x","content":"y"}}
{"type":"approval","request_id":"cli-1","approved":true}
{"type":"ask_request","request_id":"cli-2","question":{"questions":[{"question":"Which one?"}]}}
{"type":"answer","request_id":"cli-2","text":"the first"}
```

只有与正在等待的 `request_id`、type 和 payload 类型对应的回复才被消费。错误 id、用 prompt 代替回复、EOF 等都作为协议错误：不执行待审批工具，不把错位 prompt 当回答或新任务，保存当前会话、输出失败并终止。客户端必须等待 `cli_run_end` 后再发送下一次 prompt；运行期间**没有并发 prompt/cancel 入口**。提前排队的行不在 run 内处理，但若遇到审批/ask，会被视为错位输入而非跳过或偷偷消费。需要中止时给进程发 SIGINT。

人类文本、工具状态和错误诊断去除 C0/C1 控制字符（保留换行和 tab），支持中文 UTF-8。JSONL 保留数据中的原始文本，JSON 编码转义控制字符，不把它们执行为 ANSI；消费方仍须安全渲染字符串。

## 会话与退出

私有数据目录与 `sessions/` 使用 0700，文件使用 0600，进程 umask 为 0077。SessionStore 写入 `{id,cwd,messages,version:1}`；`last-session` 是上次保存的 id。只恢复合法 id、受支持版本、消息数组和存在的绝对 cwd；空 `--session` 或空的 `last-session` 是错误，不会静默新建。恢复 cwd **优先于** `--cwd`。不复制配置，也不保存 API key 或 CA 内容。

从加载前开始，CLI 对 `sessions/<id>.lock` 持有非阻塞 `flock`，持续到进程退出（`/new` 时切换到新会话锁）。第二个 CLI 无法覆盖同一个会话；锁失败或恢复校验失败不修改原会话文件。锁文件故意不删除，避免 unlink 后出现不同 inode 上的两把锁。`last-session` 只是原子更新指针，不是全局单实例锁；不同会话可并发。锁依赖本地 Linux 文件系统语义，不承诺 NFS 或非合作的第三方写入器。

正常完成、步数限制、取消和失败都尝试保存最新消息；保存失败绝不报告成功。stdout 断开不会因 SIGPIPE 直接杀掉 CLI，而会转换为失败并保存部分会话。单次退出码：0 完成、1 达步数限制、2 运行/协议/保存失败、130 SIGINT 取消。REPL/JSONL 输出每次操作的结果，正常 EOF 返回最近一次操作退出码，协议错位则立即退出。空非 TTY 输入不调用模型。

## 局限与验证

- Linux/POSIX 入口，使用 flock、poll、read 和 sigaction，不是跨平台 TUI。
- 同步 run；取消由锁自由 `std::atomic<bool>` 信号标记及线程安全 `Callbacks.cancelled` 传递。实际模型网络/进程停止速度由对应 adapter/extension 的取消轮询决定。
- 不支持并发任务、运行时切换 cwd、后台任务、配置保存或自动恢复工具进程。
- 本地目录是隐私边界，不是抵御同用户恶意进程的安全边界。
- `version` 默认 0.3.0，与 CMake 项目版本一致，可由构建定义 `AI_BASE_VERSION`（字符串宏）。

```sh
# 独立语法检查，不改构建或 core：
g++ -std=c++17 -Wall -Wextra -Wpedantic -Iinclude -Ivendor/nlohmann \
  -fsyntax-only src/cli/main.cpp examples/minimal/main.cpp examples/custom-tool/main.cpp
# 已有可执行文件后：仅本地 stdlib 假 OpenAI 服务器，不接触真实模型
python3 tests/cli_smoke.py --binary ./bin/ai-base
# HTTPS：Python 标准库 + 已有系统 openssl，只用 loopback 随机端口
python3 tests/https_smoke.py --bin-dir ./bin
# 在 adapter 重建前，仅自检临时证书/测试服务器，不运行产品二进制
python3 tests/https_smoke.py --self-test
```

HTTPS 测试在临时目录生成私有 CA、SAN/过期证书和私钥，结束后清理；验证非流/SSE/工具回合、CA 覆盖、拒绝无效证书且未接收 key、不跟随重定向、SIGINT 取消及孤立二进制运行。三示例使用同一 HTTPS 假服务。离线测试仅能验证内置根拒绝私有 CA，以及显式信任后成功；不把它称为公网证书连接的实际验收。

## 0.3.0可靠性与控制请求

自动压缩默认开启，`--no-auto-compact`关闭；`--max-tool-calls`、`--max-tool-errors`、`--no-progress-limit`、`--tool-timeout`、`--tool-output-limit`配置公共预算，`--artifact-dir`显式开启私有完整输出保存与artifact分页工具。新增 `/resume` 和JSONL `{"type":"resume"}`，不重复真实prompt或执行历史工具。

`cli_run_end` 新增error_code、finish_reason、resumable、tool_calls；partial/step_limit退出1，blocked/failed退出2。resumable不是无限自动继续指令。

未知副作用需可信宿主观察后确认：
```json
{"type":"reconcile","confirmed":true,"tool_call_id":"the-call-id","content":"observed actual outcome","exit_code":0,"is_error":false}
```
返回cli_reconcile_end（ok/error/resumable），随后可显式resume。该操作不执行工具，也不暴露为模型能力。running崩溃标记不会被prompt/resume/compact/reconcile清掉；没有记录到的结果不能猜，只能新会话或在基座外核对完整执行轨迹。

详见 [可靠性契约](../../docs/RELIABILITY.md)。
