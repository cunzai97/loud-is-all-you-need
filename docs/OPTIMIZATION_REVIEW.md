# Loud Is All You Need — 基于真实运行数据的深度优化审查

> 审查时间：2026-12-26（仅基于本机环境、代码结构与真实日志，未改动任何运行代码或服务）

---

## 一、本机实测基线数据（348 条真实听写记录）

### 1. 环境与依赖现状
- **输入法框架**：用户确认为 **IBus**（注：此前宿主 `ps aux` 曾抓到 `/usr/bin/fcitx5` 进程，但当时未核验桌面会话的 `GTK_IM_MODULE`/`QT_IM_MODULE`/`XMODIFIERS`/`im-config`，不能据此判定活跃框架；落地注入方案前应在宿主机桌面会话里复核 `env | grep -E "IM_MODULE|XMODIFIERS"` 与 `ibus version`）。
- **已装核心依赖**：
  - `.venv`：`webrtcvad=True`、`onnxruntime=True`、`pypinyin=True`、`gi=True`、`torch=True`、`silero_vad=False`。
  - `.venv-asr-hf`：`torch=True`、`transformers=True`、`onnxruntime=True`、`peft=False`、`vllm=False`。
- **代码体量**：`dictation.py` **3,556 行**、`dictation_polish.py` **1,280 行**、`dictation_training_data.py` **1,035 行**、`dictation_clipboard.py` **871 行**、`dictation_learning.py` **702 行**（且已有 `dictation_capture.py` 129 行正在拆分中）。

### 2. 投递与润色真实统计（`logs/dictation_history.jsonl`，n=348）
| 指标 | 分布 / 数值 | 关键发现 |
| :--- | :--- | :--- |
| **投递结果 (`delivery`)** | `sent`: **214 (61.5%)**、`saved`: **56 (16.1%)**、`attempted`: **28 (8.0%)**、`uncertain`: **6 (1.7%)**、`None`: 44 | **约每 6 次就有 1 次没能自动上输入框** |
| **LLM 润色 (`llm_status`)** | `ok`: **183 (52.6%)**、**`timeout`: 129 (37.1%)**、`guarded`: **35 (10.1%)**、`skipped`: 1 | **超过 1/3 的润色请求超时**，`10%` 白等后被守卫回退 |
| **LLM 耗时 (`llm_ms`)** | **p50 = 1601 ms**，**p90 = 5000 ms**，**max = 10815 ms** | 体感慢的大头几乎全在 LLM，不在 ASR |
| **真实使用窗口** | `ChatGPT (Codex)`: **284 (81.6%)**、`google-chrome`: **52 (14.9%)**、`qoder-cn`: **11 (3.2%)**、`wechat`: **1** | **96.5% 都在 Electron/Chromium 系应用**，终端为 0 |

### 3. ASR 推理与收音统计（`logs/dictation-asr.log`）
| 指标 | 数值 | 关键发现 |
| :--- | :--- | :--- |
| **正式识别耗时 (n=36)** | **p50 = 735.2 ms**，**p90 = 1219.6 ms**，max = 2200.1 ms | ASR 本身足够快 |
| **实时预览耗时 (n=8)** | **p50 = 1032.8 ms**，**p90 = 1444.8 ms** | 预览反而比正式识别慢，且与正式转写抢 GPU |
| **麦克风电平 (`rms`)** | min = **0.0024**，p25 = **0.0044**，p50 = **0.0056**，p90 = **0.0083** | **收音整体极轻**，正常说话一半以上贴着 `0.0045` 判定底线 |

---

## 二、按 ROI 排序的优化建议

### P0-1：把「37.1% 超时的 LLM 润色」从上屏路径彻底拆出去
- **数据实锤**：你的 ASR p50 只有 `735 ms`，但 LLM 润色 `timeout` 高达 **37.1%**（`129/348`），p90 直接顶到 `5000 ms` 上限。哪怕只有 `1600 ms`，也比 ASR 本身慢了两倍多。
- **建议**：
  1. **降低默认等待上限 / 按场景直出**：检查 `workbuddy-deepseek` 与 `local-1235` 谁贡献了主要超时；在 `llm_polish` 里加**熔断冷却**（连续超时 2 次自动跳过 N 分钟），别每次都干等 5 秒。
  2. **彻底保持「ASR 先上屏，润色异步/可选」**：不要让 `batch` 等 5 秒 LLM 才贴第一版文字。你的主要场景是给 ChatGPT/Codex/Chrome 派任务，先看到字比等 5 秒完美标点重要得多。
  3. **收紧 `guarded` 浪费**：有 **35 次（10.1%）** LLM 花了 1.5–2s 返回后被守卫丢掉，说明 Prompt 容易触发过度删改（例如把口语词删太多），可以在 Prompt 里更强约束“只修同音字/专业术语/断句，不改写句式、不删实词”。

### P0-2：修复「极轻麦克风电平 (`rms p50=0.0056`) + 尾音丢失」
- **数据实锤**：你当前 `rms` 中位数只有 **`0.0056`**（p25 `0.0044`），而 `_read()` 里写死的能量底线是 **`rms >= max(0.0045, noise_rms * 1.8)`**。也就是说，**你正常说话时有接近 1/4 的帧就在阈值边缘晃**，一到收尾降调自然掉下去丢最后两个字。
- **建议**：
  1. **最立竿见影（零代码）**：在 PipeWire / 系统声音设置里把麦克风输入增益拉高（或对 `parec` 采集做轻量软件 AGC / 固定增益），让正常说话 `rms` 落到 **`0.02～0.08`** 区间，从源头解决问题。
  2. **用 Silero VAD (ONNX) 替换 WebRTC VAD**：你 `.venv` 里**已经装好 `onnxruntime`**，不需要引入新重依赖，直接加载约 2 MB 的 Silero VAD ONNX 模型即可。Silero 输出连续语音概率，可以给**句中/起音**用较严阈值（防键盘杂音），给**句尾收音**用更宽阈值（保住轻声尾字）。
  3. **尾段保留策略**：`drain_ms` 维持 `650ms` 左右，且在 `dictation_capture.py` 拆分完成后把“按结束键尾音完整性”固化成自动化回归测试。

### P0-3：文本上屏针对 **IBus + Chromium/Electron (96.5% 场景)** 专项优化
- **环境实锤**：
  - 用户确认为 **IBus**（动手前请在宿主机核实实际活跃的 IM 环境变量，避免后台残留 `fcitx5` 进程干扰判断）。
  - 你 **96.5%** 的输入发生在 **`ChatGPT (Codex)`（81.6%）和 `google-chrome`（14.9%）**，**16.1%**（`56/348`）被拦成 `saved`。
- **建议**：
  1. **短期（剪贴板路径）**：先查清历史里那 `56` 条 `saved` 的具体 `reason` 占比（我们在 `dictation.py` 已加了 `未自动输入(<reason>)` 日志，跑一两天即可统计出头号元凶）。针对 Chromium/Electron 焦点切换与标题动态变化放宽误拦，并在 `saved` 时提供更醒目的气泡角标 + 一键复制提示。
  2. **中期（原生无冲突方案）**：如果剪贴板路径的 `saved` / `uncertain` 仍降不到 2% 以下，再考虑一个极轻量的 **IBus `commit_text` 桥接**（原生提交 UTF-8，完全不抢剪贴板、不发模拟快捷键、不怕网页标题变化），剪贴板保留为通用兜底。

### P1：降低预览开销 & 控制代码复杂度
- **预览反而比正式识别慢**：日志里预览 `p50 = 1032.8 ms`，比正式识别 `p50 = 735.2 ms` 还慢，说明 8s 滑动窗口预览太重，既抢占 GPU 又可能拖慢结束后的正式识别。建议把预览窗口缩短到 **4～5s** 或适当拉长间隔，或提供“仅长停顿/超长句时预览”。
- **继续拆分 `dictation.py`（3,556 行）**：你另一位 agent 正在拆 `dictation_capture.py`，方向很对。建议后续按职责拆成清晰的 4 个核心层（`capture` / `asr_client` / `delivery` / `ui`），这样改 VAD、改投递、改 UI 互不牵连，不再出现“修好 A 又弄坏 B”。

### P2：个人 LoRA 微调准备（暂不急着上）
- 目前 `.venv-asr-hf` 尚未安装 `peft`；且 `docs/personal-asr-training.md` 和 `experimental/trainer/` 已经搭好框架。
- **建议节奏**：先解决上面 **P0-1（37% LLM 超时）**、**P0-2（0.0056 极轻收音）** 和 **P0-3（16% `saved` 漏上屏）**——这三个改完体验提升远大于微调。之后等 `logs/dictation_history.jsonl` + `data/` 攒够 **300–500 条“同音/近音纠错且长度一致”** 的干净样本，再装 `peft` 从原始 `Qwen3-ASR-1.7B` 基座跑离线 LoRA。
