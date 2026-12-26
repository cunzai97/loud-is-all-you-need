# Loud Is All You Need

中文 | [English](README.en.md)

**专为 AI 编程打造的通用本地语音输入。**

**A universal local voice-input layer for AI coding.**

AI 编程时，语音输入应该让表达需求更自然，而不是让人反复修正识别结果。不同 AI 编程工具自带的语音识别能力参差不齐，尤其是中英混说的技术术语、API 名称、代码标识符和命令行参数，往往容易识别错误。换一个 Agent，又要重新适应一套输入方式。

Loud 把语音识别从 AI 编程工具中独立出来，成为 **跨 Agent 的通用输入层**：在 Linux/X11 的终端、IDE 或浏览器等普通文本输入场景中，使用同一套录音快捷键、术语词表和输入体验，无需接入任何 Agent SDK、插件或 API。

> Built for AI coding, where ordinary dictation often struggles with mixed-language prompts, technical vocabulary, identifiers, and command-line flags. Loud provides a reusable local-first voice-input layer for Linux/X11, separate from the coding agent itself. Use the same dictation workflow across tools that accept ordinary text input, with no Agent-specific integration.

- **内置 AI 编程润色模板，支持自定义 / Built-in AI coding polish prompt (customizable).** 内置专为 AI 编程口述设计的精简大模型润色提示词模板（<1000 tokens）：果断清理语气词、结巴与碎停顿，结合上下文修正开发术语误识与中途改口，严格保住文件/路径/命令/端口/数字/否定条件，并且**不打乱说话人原有的叙述顺序和语言结构**，方便对照检查。同时支持通过自定义提示词模板（`style: "custom"` + `custom_prompt`）按需调整润色风格。
- **可扩展词表与持续学习 / Hotwords & continuous learning.** 在「设置 → 个人词典」管理项目热词与术语；本地持续学习兼容 `batch` 模式的 `attempted` 历史记录，自动整理候选词、人工审核后生效。另有可选录音收集与实验性 LoRA 训练工具。
- **本地优先 / Local by default.** Qwen3-ASR 0.6B/1.7B 离线运行，新装不保存录音或长期转写正文。外部润色默认关闭，只有你明确启用相应 OpenAI 兼容服务才会发送文本；无需注册账户。
- **不绑任何编程 Agent / No Agent lock-in.** 按一下开始录音，再按一下结束。在终端、IDE 或浏览器里共用同一套快捷键、热词和润色体验，换一个 Agent 不需要换输入工具。

## 日常怎么用
1. 安装界面与 ASR 环境，准备本地 Qwen3-ASR HF 格式模型。**先看 [安装与诊断](docs/INSTALL.md)**。
2. `./dictation.sh --doctor --model "/path/to/Qwen3-ASR-1.7B"`（设置好模型之后可省略路径）。诊断不会打开麦克风、下载权重或占用显存。
3. `./dictation.sh`，右键麦克风 → 设置 → ASR 模型，选择本地模型目录并保存，再将光标放在目标应用。点麦克风或按录音键开始，再按一次结束。Esc 取消。窗口变了不会向新窗口盲目粘贴。
4. **右键麦克风 → 设置**：在「快捷键」改录音键和四个历史复制键，在「个人词典」添加热词。历史菜单显示每条文字的首尾，点击复制的是全文，不会再次输入。右键可明确卸载当前 ASR，释放它占用的设备内存。

整篇听写可在「设置 → AI 整理 → 批量模式投递」选择「粘贴优先」。识别完成后立即先贴出本地稿，同时悬浮球变为紫色「润色中…」状态；后台大模型按内置 AI 编程提示词润色完成后，只要你没有切换窗口、改变焦点或敲击键盘（**纯移动鼠标不会中断**），会自动 `Ctrl+Z` 替换成润色稿（迟到或被守卫跳过的结果仍可在右键菜单手动复制）。它会覆盖剪贴板和鼠标选区；若偶有发音段未识别，只在气泡/右键重试菜单里提醒，不往输入框里插占位符。停止后 2 分钟内可右键选择「本地重新识别上次完整录音」，仅在内存中保留最近约一小时的按键后录音。

## 设置与你的硬件
- 「计算设备」支持按显存、CUDA 优先或 ROCm 优先的策略自动选择；也可只用 CPU 或指定已识别的物理 GPU。可调显存保护、CPU 线程、ASR Python/ROCm 环境及空闲卸载时间。不能核实设备或显存时安全回退，不把瞬时内存峰值当成已知上限。
- 「语料存储」选择本地目录和挂载点，设容量、未审核样本保留期、数据盘和运行盘空闲空间保护。改目录前需暂停采集和清空待写队列；不挪动旧库。
- 「AI 整理」可选择当前段或滚动双段（上一段暂等下一段）；可选择结束后全文复核，结果只作手动复制候选，不自动覆盖已输入文字，更不成为训练金标。两段/上文/全文只有对具体纠错路由明确同意时才会发送。

## 你能控制什么
- **识别**：本地 Qwen3-ASR，不依赖云端模型服务。CPU 做兼容路径；CUDA 与特定 ROCm 设备要安装匹配的 PyTorch。0.6B 和 1.7B 原精度 HF 权重均经独立 CPU 合成语音兼容性验证；不附带权重，量化未纳入首发。详见[验证边界](docs/TESTING.md)。
- **纠错**：先有 ASR 转写，再可选交给你配置的 OpenAI 兼容文本端点。默认关闭。超时、错误或可疑改写均可保留原转写；不要把此功能当成另一次语音识别。
- **输入保护**：聚焦窗口检查、原文回退、有限失败重试和最近文字复制。X11 应用可能使用与全局热键相同的组合，录音键以及复制键均可改。
- **个性化**：个人热词和人工确认的字面修正。文本历史和个人语料是不同选项，新装均不保存。主动听写的音频只有在你开启后才会存储。可试听、校订原话、撤回和导出。公开桌面版本不会因导出而训练或替换正在使用的模型。
- **范围**：不是 Wayland/macOS/Windows 输入法，不带 TTS、声音克隆或公网 ASR 服务。录音预热、可选远程纠错与剪贴板的边界见 [隐私说明](docs/PRIVACY.md)。

## 可选：训练前离线校对
个人语料新样本包含原始听写音频和 ASR 原稿，不把实时整理稿当作真值。可通过独立的 [离线候选准备工具](docs/INSTALL.md#训练前离线校对可选)，用已运行、可核实的本机原生 llama-server 对单段文字提出有限校对建议；工具默认只计划批次，不启动模型，不发送音频，不确认金标。审核时必须试听后人工逐字确认。

## 可选：个人 ASR 实验
[experimental/trainer](experimental/trainer/README.md) 是独立的 Linux/CPU 开发工具。基于本人同意、人工逐字校对的录音训练小型 LoRA，用留出的新录音与原模型比较；默认只生成计划，不自动训练，不向日常 worker 发布。请先验证模型和本机是否适用，再决定是否投入时间校对。示例使用合成音，不带个人语料。

## 许可证
原创应用代码采用 [MIT + No Capture 1.1](LICENSE)（`LicenseRef-MITNC-1.1`），属于 source-available，不是 OSI 开源许可证，也不是 Creative Commons NonCommercial。模型权重与第三方依赖的授权独立，见 [THIRD_PARTY.md](THIRD_PARTY.md)。
