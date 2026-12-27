# 安装与诊断（Linux / X11）

## 环境
用 Ubuntu 类发行版的 **Xorg/X11 桌面**、PulseAudio 或 PipeWire-Pulse。需要 Python 3.12、GTK3/PyGObject/pycairo、X11/XTest、`xprop`、`parec` 与 `paplay`。发行版常见包名为 `python3-venv python3-gi python3-gi-cairo python3-cairo gir1.2-gtk-3.0 pulseaudio-utils x11-utils libxtst6 libsndfile1`；由系统的正常软件管理方式安装。程序不申请 sudo。

在检出的源码目录中创建相互独立的两个环境。以下是由你显式运行的**依赖安装**，不是模型下载：

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-gui.txt
python3 -m venv .venv-asr-hf
# 以下简单配置使用 CPU；希望用 GPU 时，先按本机驱动从 PyTorch 官方选择对应的构建。
.venv-asr-hf/bin/python -m pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
.venv-asr-hf/bin/python -m pip install -r requirements-asr.txt
```

界面环境使用发行版的 GTK 绑定，ASR 环境使用原生支持 Qwen3-ASR 的 Transformers。必须能导入 `transformers.models.qwen3_asr`；如固定版本在你的软件源不可用，勿随意降级后声称可用，先检查发行版与上游支持。

## 模型与第一次启动
准备 **Qwen3-ASR-1.7B 或 0.6B 的完整 Hugging Face safetensors 目录**（不是 GGUF、量化模型或任意语音模型）。原始分发地址：[1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)、[0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B)。须包含模型配置、所有权重分片、分词器和特征提取配置；目录可在外置硬盘。选好模型和解释器并保存后，可直接运行 `./dictation.sh --doctor` 读当前选项，不会写入配置。下载方式由你选择，本程序不自动下载模型。

```bash
./dictation.sh --doctor --model "/path/to/Qwen3-ASR-1.7B"
./dictation.sh
```

正常启动后，右键小麦克风 → 设置 →「ASR 模型」，选择目录并保存。需要临时锁定模型时用 `./dictation.sh --model "/path/to/Qwen3-ASR-1.7B" --asr-device cpu`；显式指定的目录优先于界面选择。自备解释器时指定 `SLASH_GUI_PYTHON` 或 `SLASH_ASR_PYTHON`；后者须安装完整 ASR 依赖。`--help` 查看实际支持的所有启动参数。先在简单文本编辑器试一句。启动程序会预热麦克风，检查时只用 `--doctor` 不会预热。

## 可选项
- **GPU**：在「计算设备」选择策略、物理卡与最低显存余量（至少 2048 MiB）、额外预算或 CPU 线程。CUDA 需要匹配驱动和 PyTorch。ROCm 需准备与 ASR Python 同版本的独立虚拟环境，默认目录 `.venv-asr-rocm`；在设置指定其目录或设置 `SLASH_ROCM_VENV`。设备识别和已加载身份须一致；未有证据的 ROCm 架构默认不选，可自行开启试验。尊重现有可见设备掩码，不等于消费级/多GPU全部已验证。显式 `--asr-device cpu` 用于排查，CPU 速度依设备而异。
- **纠错与上下文**：可配置 OpenAI 兼容文本服务，建议先用本机回环地址和明确的模型 ID。默认关闭。当前段、滚动双段与最后全文复核可以选择；必须为具体路由显式允许同次上文和全文，才会发送这些内容。切换地址后重新确认。环回地址也可能转发云端；不要把 API key 写入仓库或 issue。
- **文本历史**：默认关闭。如果希望积累文本历史做词表建议，在右键设置的「文本记录」页勾选保存转写正文并保存；关闭后不再新增，已有文件不被删除。会话内的复制与持久文本历史互不依赖。
- **空闲预加载**。在可用内存至少 4 GiB 时，启动和自动卸载后会用独立进程预先导入运行库并准备分词器。待机约占 1 GiB 内存，不加载权重、不监听端口。触发录音后会重新检查可用显存和物理卡，再加载模型。手动卸载后不自动预加载。设置 `DICTATION_ASR_STANDBY=0` 可关闭。日志中的 `startup_ms` 和 `load_ms` 分别记录启动服务和加载校验耗时，首次解码另计。
- **短句响应**。默认 Ctrl+Alt 在松开组合键时确认录音，避免误触其他组合键。新加载的 GPU 模型在录音时用一秒静音做两步预热，结果直接丢弃，不进入历史、剪贴板或训练数据。模型已热、已停止录音或真实音频已排队时跳过。日志中的 `decode_warm` 记录预热耗时，`recording` 表示预热结束时是否仍在录音。`asr_lock_wait_ms` 记录正式识别等待预热或预览结束的时间，`asr_ms` 记录实际识别耗时。
- **语料存储**：在「语料存储」设置专用私有目录（默认 XDG 数据目录的 `slash-is-all-you-need/corpus`）、挂载点、容量、未审核保留期、数据盘及运行盘的空闲空间保护。初始容量 20 GiB、未审核保留 90 日、数据盘需余 35 GiB、运行盘需余 5 GiB，均可调整为符合本机容量的安全值。显式启用个人语料后才创建目录、保存语音；切换目录时先暂停并等待队列结束。不会回退至未挂载的磁盘、自动复制旧库或改变已确认标签。
- **端口**：ASR worker 只监听 127.0.0.1，默认 8770。若已有服务，用 `--port 8771`，不要结束他人的进程。

## 训练前离线校对（可选）
先训练前逐条试听、确认原话。若希望本机模型提供文字建议，可用独立 CLI 生成候选：
```bash
# 默认计划只统计待审核条数，不读录音或发送原文。
.venv/bin/python -B src/loud_dictation/dictation_prelabel.py --dataset "/path/to/private/corpus" --limit 20
# 选已在本机运行的可信原生 llama-server。下列变量须填成你自己的服务。
.venv/bin/python -B src/loud_dictation/dictation_prelabel.py --dataset "/path/to/private/corpus" \
  --endpoint http://127.0.0.1:8080/v1 --server-pid "$LOCAL_SERVER_PID" --model "$LOCAL_MODEL_ID" \
  --capacity-gib 20 --reserve-gib 35 --limit 20 --execute
```
本工具仅允许显式选定的同用户、本机原生 llama-server，通过进程和实际监听身份等条件预检；拒绝普通公网端点、未经核实的代理及不满足限制的后端。若实际语料位于另一专用挂载点，可加 `--mount`；空间参数须与自己的采集策略协调。它不启动模型、只在本机发送本段原稿、不读取或上传音频，不自动确认正确稿。回到「个人语料」审核页面选择读取离线候选（仅草稿），试听并人工核对。CLI 与人工审核分开操作时，请暂停采集，避免同时修改待审核样本。

## 常见问题
- **没图标/没麦克风**：检查是否 X11、是否有 PulseAudio 输入源 (`pactl list short sources`)、是否有 `DISPLAY`；先看 `--doctor` 的第一项缺失。
- **能录音，识别失败**：确认模型是完整的 Hugging Face Qwen3-ASR、ASR 解释器正确；先用 CPU 区分模型问题和 GPU 环境问题。
- **文字没自动进入输入框**。切换窗口、输入框或敲键后，先试直接粘贴。若应用支持 AT-SPI 且安装了 `gir1.2-atspi-2.0`，能进一步区分同一窗口的不同控件。其他情况可从右键历史复制。某些终端/远程桌面拦截 Shift+Insert，可改为手动粘贴。
- **快捷键与别的软件打架**：换组合。程序被动观察 X11 键盘状态，不承诺独占系统已有按键。
- **不想留录音**：新装默认关闭。关闭“个人语料”停止新增；要清理已有样本请在审核页操作。不要因磁盘满而直接删除数据库一部分。
