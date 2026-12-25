# AI Base

轻量、无外部运行时依赖的 **C++ AI 运行基座**，附带薄 CLI。不是编码助手全家桶，也不是多 Agent 服务平台。

从 `ic-design-agent-offline` 的可用能力重新分层：通用核心不认识 IC，不自动发现工具/Skills，不隐式读取工程指令；产品通过注册能力和提供提示词装配。原项目及其配置、Key、会话没有迁移或修改。

## 源码仓库与离线开发包

Git 仓库保留源码、测试、文档，以及固定版本的 OpenSSL 源码包、公开 CA 和其他 vendored 源码依赖；不跟踪 `bin/`、`lib/`、构建目录、私有会话或约 314 MiB 的 `toolchain/`。

源码 checkout 可用已有宿主 C/C++ 工具链、Perl 和 make 通过 CMake 构建 SDK，见 [SDK 文档](docs/SDK.md)。默认宿主 CMake 可执行文件**不等于**生产 musl 单文件静态交付。`scripts/build.sh` 的默认离线构建需要另行提供完整开发包中的 musl 工具链，或显式设置 `CC/CXX/AR/RANLIB/STRIP` 指向 ABI 一致的外部 musl 工具链；不会自动下载或安装。构建依赖和运行依赖是两回事。

当前未替项目选择新的开源许可证；第三方来源与许可保留在 [NOTICE](NOTICE.md) 和各 vendor 目录。

## 三种使用方式

1. **直接模型调用**：摘要、分类、结构化提取，不必启动 Agent。
2. **嵌入 C++ 库**：普通应用用 `AgentSession` 装配模型、业务工具、审批/事件/存储，不重造工具循环和压缩恢复。
3. **独立 CLI / JSONL 子进程**：其他语言通过 stdin/stdout 复用，不要求开启 HTTP 服务。

当前 **0.3.0** CLI 产物约 **6.21 MiB**（6,509,072 字节，重建后实测，内含静态 TLS 和公开 CA 根证书），为 Linux x86-64 静态 PIE；不需要 Node、Python、curl、系统 C++ 动态库或系统 libssl。模型是外部 HTTP/HTTPS OpenAI-compatible 服务；基座不包含模型和推理引擎。扩展自己的运行依赖不属于基座承诺。

## 直接运行

```sh
cd /path/to/ai-base
./bin/ai-base --help

AI_BASE_URL=http://127.0.0.1:8080/v1 \
AI_BASE_MODEL=local \
./bin/ai-base '用两句话解释这个项目的定位'

# 明确启用只读工作区工具；默认没有任何工具
./bin/ai-base --cwd /path/to/project --tools read-only

# 明确启用编辑能力，写入/替换/删除仍逐次审批
./bin/ai-base --cwd /path/to/project --tools workspace

# 加载会话；恢复后的 cwd 优先于 --cwd，不会自动续跑
./bin/ai-base --session last
# 在交互模式用 /resume；JSONL 用 {"type":"resume"}
```

`AI_BASE_API_KEY` 仅从环境读取，不提供命令行 Key 参数，不保存 Key。CLI 会话默认位于 `$HOME/.local/share/ai-base`，可用 `AI_BASE_HOME` 或 `--data-dir` 隔离产品数据。终端输出过滤控制字符。

CLI 是行式 REPL，不移植旧 TUI、Web、模型管理界面或后台任务。交互命令为 `/help /new /session /compact /resume /exit`。

### HTTPS API

```sh
AI_BASE_URL=https://api.example.com/v1 \
AI_BASE_MODEL=your-model \
./run.sh '你好'

# 公司内网 CA：显式 PEM 文件替换内置公开根，不关闭证书验证
./run.sh --base-url https://ai.company.example/v1 --model your-model \
  --ca-file /path/to/company-ca.pem '你好'
```

Key 仍从 `AI_BASE_API_KEY` 读取。默认验证证书链、有效期和域名；内置 Mozilla 公开根，无需旁置 CA 文件、系统证书库或 TLS 代理。支持 TLS 1.2/1.3，不提供 insecure 开关，不跟随重定向。也可设置 `AI_BASE_CA_FILE`，CLI 参数优先。证书/CA 错误不会自动改用 HTTP 或关闭验证。详情见 [HTTPS 说明](docs/HTTPS.md)。

### 跨语言接入

```sh
printf '%s\n' '{"type":"prompt","text":"你好"}' | ./bin/ai-base --jsonl
```

stdout 只输出 JSONL 事件，stderr 为诊断。请求支持 `prompt / resume / reconcile / compact / new / session`。需要审批或提问时，宿主回复带匹配 `request_id` 的 `approval / answer`。**当前是同步运行协议**：等 `cli_run_end` 后才发下一条任务；用 SIGINT 中止，不支持运行中并发 prompt/cancel。审批/问答与同步输入约束见 [CLI 文档](src/cli/README.md)；0.3.0 新增恢复/预算契约见本页和 [可靠性说明](docs/RELIABILITY.md)。

## 小内核，能力外置

```text
include/ai_base/       C++ public API
src/core/             ToolRegistry、Runtime、AgentSession、预算/重试/压缩、事件
src/adapters/         OpenAI HTTP(S)、文件存储、安全工作区 IO
src/cli/              CLI 宿主：参数、审批、Session、JSONL
extensions/           可选文件工具、进程工具、ask、Skills
examples/minimal/     一次模型调用，无 Agent/工具/Session
examples/custom-tool/ 一个确定性 add 工具，不修改 core
examples/ic-agent/    IC 工具和提示词，只属于这个产品示例
# 产品装配示例：「时程」排期助理住在 ~/work/ai-contribution/assistant/（依赖本仓库运行时 + 工具链）
vendor/               随源码提供的 JSON/HTTP 库
scripts/build.sh      包内 musl 工具链离线构建
```

公共接口分为 `runtime.hpp / session.hpp / adapters.hpp / extensions.hpp`；实现按运行库、适配器、扩展分为静态库。`Runtime` 不链接 CLI/IC 才能工作；只构建 `ai_base_core` 不需要编译模型适配器或扩展。

默认不加载工具。IC、文件编辑、shell、外部工具、Skills 都由宿主显式注册。不存在自动下载、插件市场、动态库加载、云端 tracing、MCP 服务或内置长期记忆。

## 示例

```sh
# 单次模型请求，发送的请求不包含 tools
./bin/minimal-chat '一句话问候'

# 工具循环，注册 add(a,b)，示例提示要求模型计算 19+23
./bin/custom-tool

# 独立 IC 产品：只读文件工具 + 三个 IC 工具；没有 shell/编辑权限
./bin/ic-agent '盘点工程并指出证据缺口' /path/to/ic-project

# 可选，显式增加原项目的三个 IC Skills
./bin/ic-agent '检查 RTL' /path/to/ic-project ./examples/ic-agent/skills
```

连接参数仍取 `AI_BASE_URL / AI_BASE_MODEL / AI_BASE_API_KEY`。示例答案用 JSON 引号转义输出。真实模型是否选择某个工具由模型决定；测试使用可控假模型验证执行链路。

不改内核添加工具的完整示例在 [custom-tool/main.cpp](examples/custom-tool/main.cpp)。外部进程 manifest、Skill 资源读取见 [扩展文档](extensions/README.md)。

## 离线构建

包内附带原项目的 musl 工具链和固定版本的 OpenSSL 源码包。构建需要已有 Perl（>=5.10）和 make；不运行包管理器、不在线下载、不安装到系统：

```sh
./scripts/build.sh
./check.sh
```

产物在 `bin/` 和 `lib/`，可只复制 `bin/ai-base` 运行。**整个开发目录不是 2 MiB**：附带工具链约 314 MiB 是为了断网重建，并不是运行依赖。库必须使用与宿主 ABI 相容的编译器构建；musl 静态库不要直接混入 glibc 宿主。

已有系统 CMake/C++17 时也可做开发构建：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j4
ctest --test-dir build --output-on-failure
# 或只构建通用 core，不编译 CLI/扩展
cmake --build build --target ai_base_core
```

此 CMake 默认是系统工具链开发构建，不能把其产物当作静态交付证明。静态交付以 `scripts/build.sh` 产物为准。

## 安全与明确的限制

- 写入、替换、删除、shell 默认要求审批；缺少审批回调即拒绝。`--yes` 会批准所有危险能力，不是仅批准文件编辑。
- 工作区内容 IO 使用目录 fd + `openat(O_NOFOLLOW)`；拒绝读写符号链接，即使链接仍在工作区内。删除链接本身不跟随目标。目录扫描不是竞态安全快照。
- 外部工具是可信本地代码，继承用户权限和环境；`approval=never` 不会赋予只读保障。**审批和路径检查都不是 OS 沙箱。**不可信环境仍需独立账户/容器等。
- HTTPS 默认使用内置公开根，显式 CA 文件替换这些根；不隐式信任系统/环境 CA。仍保留 HTTP 以连接本地推理服务，不要通过不可信明文网络发送 Key。静态 TLS 与 CA 更新须重新构建、发布。
- 只执行 native `tool_calls`；答案中的 `<tool_call>` 等文本不提升为动作。
- 上下文预算使用本地字节估算，不是精确 tokenizer。`AgentSession` / `Runtime` 默认 `auto_compact=true`；旧历史与活跃轮次可分块、分层摘要，保留真实 user 和完整工具批次，fit + commit 事务失败不改原历史。
- 结果区分 `completed / partial / blocked / cancelled / step_limit / failed`。只在 `resumable=true` 时由宿主显式续跑；未知副作用必须先人工核实，不能自动重试。恢复到 `running` 的崩溃会话只能新建会话，不能用 prompt/compact/resume 洗掉未知状态。
- 工具默认内联 64 KiB；只有注入 `ArtifactStore` 才默认收集至 8 MiB，否则总量也是 64 KiB。没有隐式产物写文件；native handler 只能协作取消/超时，不能强杀 C++ 线程。
- 不承诺副作用 exactly-once、任意异常后继续、断电后续跑工具、同一会话并行写入、自动多 Agent 编排或所有模型协议兼容。
- 项目授权与第三方来源见 [NOTICE.md](NOTICE.md)；尚未替原作者选择新的开源许可证。

## 可靠性默认与 CLI 控制

`Model::complete` 是原始一次请求；`complete_with_retry` 是公共安全单请求执行器（统一校验、有限重试，不执行工具）。普通应用推荐 `AgentSession`；需要自行持有历史时用 `Runtime::run / resume`。工具失败、非零退出、空成功、截断及 artifact 引用以 content envelope 进入模型上下文；小且非空的成功结果保留原文。状态以 typed 本地 `_runtime` 元数据为准，不从输出文本猜测。

默认每次 run/resume 最多 32 个模型轮次、128 次工具处理尝试、3 次连续工具错误、3 次连续相同调用/结果；摘要请求及其重试共享 32 次预算。真实 Provider 的 context-limit 错误最多触发一次自动压缩恢复。达到限制就停，不自动无限循环。

```sh
./bin/ai-base --max-steps 32 --max-tool-calls 128 --max-tool-errors 3 \
  --no-progress-limit 3 --tool-timeout 600 --tool-output-limit 65536
# --no-progress-limit 0 禁用相同调用/结果检测；--no-auto-compact 关闭自动压缩
# 显式保存超内联输出并注册分页读取 artifact 工具
./bin/ai-base --artifact-dir /path/to/private-artifacts
```

`--tool-timeout` 单位为秒，`--tool-output-limit` 单位为字节。`--session` 只加载历史；`/resume` 或 JSONL `resume` 才续跑。CLI 与 SDK 会话格式迁移需校验：SDK restore 拒绝缺 lifecycle 状态的旧文档；CLI 可加载合法旧历史接收新 prompt，但不能猜测 resume。

接入下一个产品见 [SDK 使用](docs/SDK.md)，完整停止/恢复契约见 [可靠性说明](docs/RELIABILITY.md)，分层与线程契约见 [架构说明](docs/ARCHITECTURE.md)，验证范围见 [验证说明](docs/VALIDATION.md)。
