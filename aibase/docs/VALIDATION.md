# 0.3.0 验证范围与证据

本次已完成 0.3.0 静态 musl 构建与独立 CMake Debug 构建，两个路径均跑过全部下列行为回归。没有安装软件、调用真实模型/Key、读取真实会话或重启服务。SDK 文档片段另做已有 g++ syntax-only 检查。测试均使用临时目录、loopback 假服务和临时 PKI，不把假模型测试当作公网或摘要质量验收。

## 已执行通过

`check.sh` 编排 **5 个独立 C++ 测试程序**，CMake 同样注册 **5 个 CTest**：core、files、extensions、reliability、session。`tls-transport-test` 需 Python HTTPS fixture 参数驱动，不是第6个独立 CTest。

| 测试 | 当前源码覆盖 |
|---|---|
| core-test | 单请求/注册/别名/Schema、审批、回调停止、批次补齐、有限模型重试、步数与上下文、摘要事务 |
| files-test | 越界/NUL/..、符号链接、只删链接、缺失父目录、0600、类型/大小；wrap=openat 确定性竞态边界 |
| extensions-test | 显式工具注册、工作区/ask/manifest/Skill、注册事务、双向进程 IO、SIGPIPE、非零退出、输出/超时/取消/异常清理、IC 证据工具 |
| reliability-test（新增） | 统一 finish_reason/空响应校验、重试/过滤、模型可见工具结果、typed未知状态/人工确认、预算/重复检测、native deadline/artifact、resume、UTF-8分块和活跃单轮压缩 |
| session-test（新增） | AgentSession 生命周期、running崩溃保护、lease/保存失败、续写/不重放、reconcile审计/歧义拒绝/剩余阻塞、恢复回滚、并发/重入拒绝、压缩、文件 lease/artifact |

两个构建路径均通过 **5 个 C++ 测试程序（CMake 5/5 CTest）及 68 项 Python 测试：CLI 16、HTTP/模型35、HTTPS17**。方法中的子用例与 C++ 内部断言多于这些程序/方法计数。

- `architecture_check.py`：分层、无旧数据目录、四个产品产物无 ELF INTERP/NEEDED。
- `cli_smoke.py`（16）：参数、显式工具、完整stdin、私有会话/Key不落盘、cwd/锁、SSE取消/断管、同步JSONL审批/问答、错位协议、失败/步数保存、running不能被新prompt洗掉、compact/shell。
- `model_smoke.py`（35）：URL、SSE/非流、reasoning/交错调用、有限重试/认证/usage降级、缺终止/空输出/截断/过滤、stop-native兼容、不执行文本标签、显式resume不重复user或已完成工具、真实context错误一次压缩恢复、私有artifact、三个示例。
- `https_smoke.py`（17）：临时私有PKI、链/域名/过期/坏CA拒绝、TLS1.2/1.3与RSA/ECDSA/SNI、重定向不转发Key、取消、二进制单独运行、示例工具回合、系统CA不覆盖；直接SDK子进程验证线程SIGPIPE mask/全局disposition恢复与真实默认信号终止。

所有行为 fixture 应只用临时目录、loopback 随机端口与假 Key。TLS fixture 用已有 openssl 生成临时PKI；Python/OpenSSL CLI 是开发测试依赖，不是产品运行依赖。源码包/CA来源与校验见 [HTTPS](HTTPS.md)、NOTICE；构建不在线下载。

## 实测构建与回归命令

```sh
./scripts/build.sh
./check.sh

# 已有系统工具链的独立 Debug 路径
cmake -S . -B /tmp/ai-base-dev-build -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/ai-base-dev-build -j2
ctest --test-dir /tmp/ai-base-dev-build --output-on-failure
python3 tests/cli_smoke.py --binary /tmp/ai-base-dev-build/ai-base
python3 tests/model_smoke.py --bin-dir /tmp/ai-base-dev-build
python3 tests/https_smoke.py --bin-dir /tmp/ai-base-dev-build
```

CMake 是第二条编译路径，含同一 OpenSSL 的静态重建，不等同 musl 交付。check.sh 在缺 Python 或 openssl 时会跳过相应开发测试；必须记录实际执行/跳过，不能仅靠脚本退出0宣布完整验收。

## 最终静态产物

重建后重新确认 CLI 版本0.3.0、产物体积和架构检查。四个产品 ELF 为 x86-64 static PIE、stripped，无 INTERP 或 NEEDED。

| 程序 | 当前字节数 | 约 MiB |
|---|---:|---:|
| ai-base | 6,509,072 | 6.21 |
| minimal-chat | 6,046,224 | 5.77 |
| custom-tool | 6,189,584 | 5.90 |
| ic-agent | 6,423,056 | 6.13 |

这是文件体积，不是 RSS、吞吐或启动速度 benchmark。包内 musl 工具链约314MiB是离线开发包，不是运行依赖。OpenSSL3.5.9与公开CA静态编入程序，不要求 Node/Python/curl、系统libssl/provider.so/公开CA旁置文件；通用 CLI 可只带一个 bin/ai-base，业务扩展的自身依赖不在此承诺内。

## 未验证／不承诺

- 没有真实模型/API Key、公网 HTTPS Provider 验证；假模型/临时PKI不证明所有 API 兼容或长上下文摘要质量。
- 未在另一台离线机器、RHEL/CentOS、其他架构实际执行；静态 ELF 不代替目标系统验收。
- 没有精确 tokenizer、性能/RSS、开机自启、多用户 sandbox、MCP 或任意异常继续的保证。
- native handler 只有协作 deadline，不是强杀线程；process 监管不是 OS 隔离，不能保证副作用回滚/exactly-once。
- running 崩溃会话的未记录副作用不能推断或续跑；SDK/CLI旧会话迁移不承诺完全互通。
- IC hdl_outline 是词法扫描，report_metrics 是关键词证据提取，不是 HDL 编译器或 signoff 判定。
- 基座主动不迁移旧TUI/Web及所有旧协议能力，不宣称完整替代原产品；项目许可证尚未替原作者选择，第三方义务见 NOTICE.md。

## 原项目保护

原项目 ic-design-agent-offline 的源码、配置、Key、Session 未迁移或修改。初始交付曾记录并对照其Git状态/diff与src/agent/*哈希；本次再次校验原项目7个 src/agent 源文件的已记录 SHA256，全部一致。

当前可靠性契约见 [RELIABILITY](RELIABILITY.md)，它描述实现与停止边界，不代替测试运行证据。

最终日志：`/tmp/ai-base-reliability-build.log`、`/tmp/ai-base-reliability-check.log`、`/tmp/ai-base-cmake-reliability-final.log`。新增组合回归包含 partial→compact→resume 精确前缀、expected edit error 纠正、CLI 人工确认未知结果后续跑不重执行、脱敏/畸形 filtered SSE 禁止重试。

另用宿主 g++ 对最终 reliability-test 执行 AddressSanitizer/UndefinedBehaviorSanitizer（含泄漏检测），通过；覆盖超大/负数/异常形状usage不会中断有效任务或发生有符号溢出。输出预算在最终内容前耗尽（含只有thinking）返回partial/output_limit并可显式续答，不伪装完成或误重试。
