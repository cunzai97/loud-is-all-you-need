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

## 桌面语音输入悬浮球（CPU）

项目另带一个轻量的 GTK3 桌面听写工具。它使用独立的 `8770` 端口把 Qwen3-ASR 常驻在 CPU，不占用 GPU，也不会依赖主助手、LLM 或 TTS 服务。当前实现面向 Linux X11；Wayland 会阻止通用的全局快捷键和向其他应用注入按键。

```bash
./dictation.sh
```

- 按住悬浮球或 `Ctrl+Space` 说话，松开后立即停止录音并识别，不依赖环境噪声和停顿判定。
- 拖动悬浮球不会提交录音；单次最长录制 30 秒。
- 识别结果会通过 X11 通用的 `Shift+Insert` 文本粘贴到录音开始前的焦点窗口，兼容终端与浏览器输入框；程序会临时同步并随后恢复中键选择区，目标窗口失效时仍会保留在系统剪贴板。
- 拖动悬浮球可改变位置，右键可以再次输入上次文字或退出。
- ASR 日志写入 `logs/dictation-asr.log`；退出悬浮球会同时释放常驻 CPU 模型。

如需每次登录桌面后自动启动：

```bash
./scripts/install-dictation-autostart.sh
```

默认复用 `config.env` 的 `ASR_MODEL`，也可以通过 `DICTATION_ASR_PORT`、`DICTATION_CPU_THREADS` 或命令行 `--model`、`--port` 调整。若仍希望使用旧的停顿自动提交方式，可显式使用 `./dictation.sh --auto-stop`。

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
