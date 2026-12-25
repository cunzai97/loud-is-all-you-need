# 把基座用于下一个产品（0.3.0）

应用负责业务语义/工具、模型连接与真实窗口、权限审批、UI 和存储接线；通用工具 loop、终止判定、有限重试、上下文压缩与停止恢复由基座提供，不复制 CLI 循环。

## 选择入口与依赖

- 一次摘要/分类/提取：推荐 `complete_with_retry` 公共安全执行器；只需原始一次请求时用 `Model::complete`，不创建 Agent。
- 普通工具应用：推荐 `AgentSession`（`ai_base/session.hpp`），默认 `auto_compact=true`，可注入 SessionStore。
- 需自行持有消息数组的宿主：`Runtime::run / resume / compact`，同样使用通用循环，但生命周期/持久化由宿主承担。
- 自定义 Model 可只链接 core；HTTP(S) 用 adapters（传递链接 HTTP + core）；工作区/进程/Skills/artifact reader 再显式链接 extensions。
- 其他语言用 CLI JSONL 子进程，不需要 C++ ABI 或 Web 服务。

```cmake
set(AI_BASE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(AI_BASE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(/path/to/ai-base ai-base-build EXCLUDE_FROM_ALL)
add_executable(my-product main.cpp)
target_link_libraries(my-product PRIVATE ai_base_adapters)
# 需要 register_workspace_tools 等时改为 ai_base_extensions
```

宿主同一 C/C++ 编译器/ABI 静态重建包内 OpenSSL，需要已有 Perl/make；不找系统 libssl、不在线下载。不要把 musl 静态库混入 glibc 宿主。

## 安全单请求

```cpp
#include "ai_base/adapters.hpp"
using namespace ai_base;

OpenAIConfig config;
config.base_url = "http://127.0.0.1:8080/v1";
config.model = "local";
config.stream = false;
// config.api_key 由宿主从安全配置读取，不写进源码。
OpenAIModel model(config);
ModelRequest request;
request.messages = json::array({{{"role", "user"}, {"content", "把这段文本归类"}}});
auto response = complete_with_retry(model, request); // 校验 + 有限重试，不执行工具
// 原始一次请求可用 model.complete(request)，没有通用重试包装。
// response.finish_reason 仍需业务判定：length 不等于完整结果，content_filter 是拒绝。
```

安全执行器与 OpenAI adapter 统一校验 finish_reason，拒绝空成功/缺失终止；完整 native 工具批次也可能 finish=stop。单请求 API 只返回 ModelResponse，不替宿主执行工具或给结构化业务结果背书。`extra_body["response_format"]` 可按上游协议透传，但业务仍须验证内容/Schema。

HTTPS 只需 `base_url=https://...`，默认验证内置公开 CA 链和域名。私有 CA 用 `config.ca_file` 显式 PEM **替换**内置根，无 insecure/失败降级。SDK 不隐式读取环境配置；`AI_BASE_CA_FILE` 是 CLI/示例入口。见 [HTTPS](HTTPS.md)。

## 推荐的 AgentSession 装配

以下片段接续上面的 `model`：

```cpp
#include "ai_base/session.hpp"

ToolRegistry tools;
Tool tool;
tool.name = "lookup";
tool.description = "Lookup a key in this application's trusted dictionary.";
tool.parameters = {{"type", "object"}, {"properties", {{"key", {{"type", "string"}}}}},
                   {"required", json::array({"key"})}, {"additionalProperties", false}};
tool.requires_approval = false; // 仅可信、明确安全的能力免审批
tool.side_effects = false;     // 明确声明确实只读；免审批本身不代表无副作用
tool.execute = [](const json& args, const ToolContext& context) -> ToolResult {
    context.check(); // 协作取消/超时；长循环中须反复检查
    return {"value for " + args.at("key").get<std::string>(), false, 0};
};
tools.add(std::move(tool));

RunOptions options;
options.system_prompt = "You are this product's assistant.";
options.context_window = 32768; // 按实际模型设置，不是自动探测
options.max_tokens = options.reserve_tokens = 4096;
// options.auto_compact 默认 true；其他预算与输出限制见 RELIABILITY.md。
FileSessionStore store("/path/to/private-product-sessions"); // 显式选择存储；也可不传
AgentSession session(model, tools, options, &store);
Callbacks callbacks;
callbacks.approve = [](const std::string&, const json&) { return false; };
auto result = session.run("查询 key", callbacks);
// 检查 status/error_code/finish_reason/resumable/tool_calls，而非只看 answer。
// 只有宿主明确决定继续且 result.resumable 时，才调用 session.resume(callbacks)。
```

`Tool` 集中定义 name/description/Schema/execute/审批属性/aliases/validate/side_effects；增添业务工具不改 core。新工具默认要求审批且 side_effects=true，缺审批回调拒绝。`Tool.execute` 直接调用会绕过 Runtime 策略，不作为普通产品入口。小非空成功原文进入模型；失败、非零退出、空成功、截断与产物引用通过 content envelope 可见，不靠 error 文本猜状态。

`AgentSession` 管理 `run / resume / compact / restore / snapshot / reconcile`，并发/回调重入 fail fast。注入 store 后执行前保存 running，结束后保存合法部分历史；锁/保存失败不是成功。restore 保留文件 cwd，拒绝无 lifecycle 的旧文档；CLI 与 SDK 格式不承诺完全互通。恢复 running 崩溃记录不能 prompt/compact/resume，只能新建 AgentSession。

未知副作用先停，宿主核实外部实际结果后才能 `session.reconcile(call_id, confirmed)`；它只记录审计、更新确认结果并保存，不执行工具。ID 跨批次重复会拒绝，不能确认未记录动作。确认不保证其他阻塞都解除，需检查 `snapshot()["last_run"]["resumable"]`。低层对应 `reconcile_tool_result(messages, id, confirmed)`。

## 显式产物存储

```cpp
#include "ai_base/extensions.hpp"
FileArtifactStore artifacts("/path/to/private-product-artifacts");
options.artifact_store = &artifacts;
register_artifact_tool(tools, artifacts); // 可选分页 reader，Runtime 不自动注册
// 应在构造新 AgentSession 前完成 options 与 registry 的全部装配。
```

默认内联 64 KiB。只有注入 store，总收集预算才默认 8 MiB，否则也是 64 KiB，没有隐式写文件。FileArtifactStore 单件 8 MiB、页 64 KiB；超过总预算不保证完整产物。存储对象生命周期须覆盖会话和 reader，预算不是内存配额或 OS 隔离。

## 低层历史与回调

```cpp
Runtime runtime(model, tools);
json messages = json::array();
auto result = runtime.run(messages, "新请求", options, callbacks);
// 宿主显式确认可继续后：runtime.resume(messages, options, callbacks)
// resume 不重复原 prompt；已有 tool result 不重放。
```

消息与本地 typed `_runtime` 状态由调用者可信维护；不要从工具内容中的 execution_uncertain/error 字段推断 checkpoint。event/approve/ask/output 同步，cancelled 可能被网络 watcher 并发轮询，必须线程安全、快速、不阻塞。native handler 用 context.check/output 协作；超时后返回 actual result 会 blocked，不是强杀线程。process 扩展受监管，但宿主不能自动 reap 子进程，不能设置 SIGCHLD=SIG_IGN/SA_NOCLDWAIT，也不是 sandbox。

## 包内静态工具链与隔离

已有 `scripts/build.sh` 产物时：

```sh
./toolchain/bin/x86_64-linux-musl-g++ -O2 -std=c++17 -static -pthread \
  -Iinclude -Ivendor/nlohmann main.cpp \
  lib/libai_base_adapters.a lib/libai_base_http.a lib/libai_base_core.a \
  lib/libssl.a lib/libcrypto.a -ldl \
  -Wl,--gc-sections -o my-product
```

扩展库放 adapters 前；自定义 Model 可只链接 core。CLI 产品用独立 `--data-dir / --system / --tool-dir / --skill-dir`，不复用另一产品真实会话。工具/Skills/工程规则都须显式装配。

0.3.0 不宣称永久 ABI/API 稳定、所有 Provider 兼容、精确 tokenizer 或任意异常恢复。完整预算、压缩事务与停止/恢复规则见 [可靠性说明](RELIABILITY.md)，验证证据见 [VALIDATION](VALIDATION.md)。

## 预期工具失败与恢复判定

工具实现可返回 `ToolResult{"known failure", true, 1}`，或抛 `ToolError("known pre-execution failure")`，交由基座把错误状态传给模型继续。不要把未知副作用谎报已知失败。副作用handler的未知异常仍blocked；只读标签必须来自可信业务声明，而非免审批推断。`ToolContext.side_effects` 将描述符传给进程监管。

`resumable_history(messages)` 提供统一checkpoint判定；高层AgentSession另检查持久化状态。最新partial或completed答案的精确末尾消息是压缩锚点，不能被摘要吞掉。AgentSession.compact可能返回false，这不意味着可以自行截断历史。
