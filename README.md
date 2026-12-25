# Local Voice AI

可安装的 Linux 本地实时语音助手核心：

- ASR：Qwen3-ASR-0.6B-hf，独立 Transformers 5 worker，NVIDIA CUDA 或 CPU。
- TTS：Qwen3-TTS 1.7B Base，支持参考音频声音克隆。
- TTS：Fun-CosyVoice3-0.5B，独立 worker，支持 V100 FP16、中文零样本声音克隆、情绪/语速指令和双向流式推理。
- 可选 TTS：IndexTTS-2.5，独立 worker，支持 CUDA/CPU、中文零样本声音克隆和 Qwen 文本情绪控制。
- LLM：由用户在设置中接入 OpenAI API 或任意 OpenAI 兼容接口；程序不启动本地 LLM。
- 记忆：SQLite 全本地存储，中文相关性召回，不常驻占用 GPU。

## 启动

```bash
cd /home/pan/work/local-voice-ai
./start.sh
```

打开 <http://127.0.0.1:8765>，在设置中配置 LLM API、下载语音模型，然后允许麦克风访问。

## 语音会话引擎（Pipecat）

`/ws` 上的实时语音会话已换成 [Pipecat](https://github.com/pipecat-ai/pipecat) 流水线
（`bot/`），模型 worker、参考音频、记忆库、设置与前端旧协议全部复用，页面和 `/api/*`
不变，所以**只有一个进程、一个端口**（8765）：

```bash
./scripts/start-app.sh        # 或 systemctl --user restart local-voice-ai
```

顺带加了「逐句情绪」：模型按固定 JSON 格式回答，每句话自带语气描述
（如 轻声安慰 / 笑着打趣），逐句交给 IndexTTS-2.5 的情绪模块合成，语音听着更像真人。

回退旧实现：`config.env` 里 `VOICE_ENGINE=legacy` 后重启服务。
详细结构、安装、已知限制见 [`bot/README.md`](bot/README.md)。

独立调试进程（不装 torch，跑在 8769）：`./scripts/start-bot.sh`，
联调打开 <http://127.0.0.1:8765/?ws_port=8769>。

## Linux 服务安装（仅手动启动）

安装用户级服务单元（不需要 root，不会开机或登录自启）：

```bash
./scripts/install-linux-services.sh
```

安装后只在执行 `./start.sh` 时启动主程序与语音 worker；所有服务保持禁用状态。

首次使用 Fun-CosyVoice3 时，可先安装它的隔离运行环境：

```bash
./scripts/install-cosyvoice-runtime.sh
```

## Linux 桌面构建

项目仅维护 Linux 构建：

```bash
./build/build-linux.sh
```

桌面壳使用 PySide6 WebEngine。设置、记忆和参考音频默认保存在 `$XDG_DATA_HOME/local-voice-ai`（默认 `~/.local/share/local-voice-ai`）。

## 桌面语音输入悬浮球（X11）

运行 `./dictation.sh`，或使用已安装的用户服务 `dictation-bubble.service`。两种入口只需选一种。Ctrl+Alt 或单击悬浮球切换录音，Esc 取消未提交的内容。默认静音 1.2 秒分段，单段最多 25 秒，停止时保留 250 毫秒收尾。麦克风常驻，仅保留最近 1.5 秒环形缓冲。按键前最多 800 毫秒可用于补齐句首，按键后必须有语音证据。

- 首次录音与模型启动并行。按次探测 7900 XTX（可用至少 6144 MiB）、V100（至少 5632 MiB）、CPU。已在本次服务中加载的设备可以复用。GPU 加载失败或转写失败时保留音频顺序回退。下一次录音重新评估。默认闲置 60 秒且队列已排空后退出专用进程，约每 10 秒检查一次。仅 GTK 和麦克风常驻，闲置不保留 ASR 的 GPU 上下文。
- ASR 使用专用端口 8770，只管理自己创建的进程。已有其他服务占用该端口时拒绝接管。主助手的 8766 服务独立。模型路径可用 `--model` 设置，脚本会读取 config.env，直接运行 Python 时请使用环境变量或参数。
- `--asr-device auto|rocm|cuda|cpu`、`--silence-ms 1200`、`--asr-idle-seconds 60` 可覆盖默认行为。空闲时间 0 表示不自动退出。可用 `DICTATION_ROCM_VENV` 指定相同 Python 版本的 ROCm 虚拟环境，默认检查 .venv-asr-rocm，再检查本机 ComfyUI-ROCm714 的 .venv-rocm10.1。只对 AMD 子进程设置依赖路径，不改变 ComfyUI 或系统 Python。ASR 虚拟环境提供固定版本的 Transformers。当前选择器按本机单张 Navi 31 24 GB 与 NVIDIA 设备 0 设计。
- GPU 就绪时，每约 4 秒对最近最多 8 秒语音做临时预览，实际提交仍按完整分段转写。预览不写入历史，不触发大模型。正式结果先做本地断句、口吃和型号规范化。润色沿用个人配置的模型顺序，默认等候最多 1600 毫秒，超时或关键内容变化时保留本地文本。只粘贴一次，不自动执行撤销。
- 目标窗口、焦点或标题变化，以及停止后继续手动操作时，结果可能改为暂存。右键可复制待取回文字。X11 只能确认粘贴按键已发出，无法保证目标应用已接收。Esc 无法撤回已经发出的段落。
- 右键“记住一处纠错…”可保存短语替换和热词。个人偏好 dictation_prefs.json 支持热更新。`live_preview` 控制预览，`llm_polish.wait_ms` 控制等待上限（0–5000 毫秒），`coding_mode` 为 auto/on/off。可添加 `"project_hotwords": {"my-project": ["AppRouter", "useSession"]}` 按标题或同次录音前文匹配。标题仅本机匹配。ASR 仅取少量词，避免整表复述。
- `logs/dictation_history.jsonl` 的新记录中 candidate 是拟提交文本，delivery 为 sent/saved/cancelled，final 仅记录已发送的文本。模型进程日志在 `logs/dictation-asr.log`。离线测试运行 `.venv/bin/python -m pytest -q tests/test_dictation.py`。

## 设置页

- OpenAI 兼容 API：Base URL、API Key、模型名和连接测试；API Key 文件在 Linux 下使用 `0600` 权限。
- 系统提示词：可在设置中自定义助手身份、语气和回答规则，保存后即时生效并在重启后恢复。
- 模型管理：所有 ASR/TTS 默认从 ModelScope 下载，可手动切换到 Hugging Face 备用源。
- 运行设备：ASR 与 TTS 可在设置中统一切换 CUDA/CPU；CPU 使用 FP32，CUDA 优先用于实时对话。
- TTS 引擎：可在 Qwen3-TTS 1.7B、Fun-CosyVoice3-0.5B 与 IndexTTS-2.5 之间切换；三者共用参考音频，切换时卸载旧引擎。
- CosyVoice 风格：可填写情绪、语速和说话风格指令，例如“开心、亲切，像朋友聊天，语速稍快”。
- 长期记忆：启用开关、召回数量、历史查看和显式清空。

停止语音 worker 和应用服务：

```bash
./stop.sh
```

手动启动日志位于 `logs/asr.log` 和 `logs/app.log`；systemd 安装方式可用 `journalctl --user -u local-voice-ai -u local-voice-asr` 查看。运行配置在 `config.env`。

## 操作

- 正常说话，停顿约 0.65 秒后自动提交识别。
- 麦克风输入使用 WebRTC VAD、动态能量阈值和低频/窄带噪声过滤；低语音证据的单独“嗯/啊/呃”不会提交给 LLM。
- AI 播放语音时再次说话会触发打断。
- 文本框可以绕过 ASR，测试 LLM 与 TTS。
- systemd 安装方式会启动 ASR/TTS worker，模型在第一次使用时按设置惰性加载。
- ASR-only 接口：`GET /api/asr/status`、`POST /api/asr/load`、`POST /api/asr/transcribe`、`POST /api/asr/unload`。转写接口接收 16kHz 单声道 PCM16 的 Base64 数据。
- TTS 按需加载；只有导入参考音频并开始合成后才会占用对应显存。
- IndexTTS-2.5 在 V100 上使用 GPT FP16 + S2Mel FP16 autocast，语义 codec 与 BigVGAN 保留 FP32，不走缺少原生硬件支持的 BF16；S2Mel 默认使用 `torch.compile`，一次性编译发生在模型加载阶段。可用 `INDEX_TTS_S2MEL_FP16=0` 或 `INDEX_TTS_TORCH_COMPILE=0` 分别回退。Qwen 情绪模型会结合回复内容和“声音风格 / 情绪指令”自动生成情绪向量。CPU 使用 FP32，但不适合实时对话。
- Fun-CosyVoice3-0.5B 默认以 FP16 在 V100 上运行；精简安装约占 5.1GB，不下载未使用的 RL、TensorRT 和批处理重复权重。
- TTS 使用参考录音克隆音色。建议准备 5–15 秒、单人、无背景音乐的 WAV、FLAC、MP3、OGG、M4A 或 AAC；当前 x-vector 模式不要求参考文本。
- 在页面右侧“REFERENCE AUDIO”中选择文件即可导入。这里不预提取音色；参考音频保存在 `~/.local/share/local-voice-ai/voice-clone/`，合成时由 TTS 模型直接读取，重启后自动恢复。
- 也可以在 `config.env` 填写 `TTS_REF_AUDIO` 和 `TTS_REF_TEXT`；`TTS_X_VECTOR_ONLY=false` 的 ICL 模式质量更好。

## 当前模型路径

- ASR：`/media/pan/未来/LLM/qwen/Qwen3-ASR-0.6B-hf`
- TTS：`/home/pan/work/qwen-tts-webui/models/models/Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/master`

应用仅绑定 `127.0.0.1`，不会暴露到局域网。浏览器使用 WebRTC 回声消除与降噪，并关闭自动增益；后端使用 WebRTC VAD、动态能量阈值和频谱过滤做断句。
