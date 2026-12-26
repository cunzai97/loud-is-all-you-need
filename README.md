# Loud Is All You Need

> *咆哮式编程，语音优先。*（致敬 *Attention Is All You Need*，原名 `Local Voice AI`。）

可安装的 Linux 本地实时语音助手与 X11 桌面听写核心：

- ASR：Qwen3-ASR-0.6B-hf，独立 Transformers 5 worker，NVIDIA CUDA 或 CPU。
- TTS：Qwen3-TTS 1.7B Base，支持参考音频声音克隆。
- TTS：Fun-CosyVoice3-0.5B，独立 worker，支持 V100 FP16、中文零样本声音克隆、情绪/语速指令和双向流式推理。
- 可选 TTS：IndexTTS-2.5，独立 worker，支持 CUDA/CPU、中文零样本声音克隆和 Qwen 文本情绪控制。
- LLM：由用户在设置中接入 OpenAI API 或任意 OpenAI 兼容接口；程序不启动本地 LLM。
- 记忆：SQLite 全本地存储，中文相关性召回，不常驻占用 GPU。

## 启动

```bash
cd /path/to/loud-is-all-you-need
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

运行 `./dictation.sh`，或使用已安装的用户服务 `dictation-bubble.service`。两种入口只需选一种。Ctrl+Alt 或单击悬浮球切换录音，Esc 取消未提交的内容。默认静音 1.2 秒分段，单段最多 25 秒，默认停止后继续收音 450 毫秒，最后一段保留完整已捕获的尾部，不再按 VAD 裁切弱音。麦克风常驻，仅保留最近 1.5 秒环形缓冲。按键前最多 800 毫秒可用于补齐句首，按键后必须有语音证据。

- 首次录音与模型启动并行。按可配置顺序探测 AMD ROCm、NVIDIA CUDA 或 CPU；可指定物理显卡、保留显存和额外安全余量。设备映射必须能被核对，无法确定 GPU 身份时保守回退。已在本次服务中加载的设备可以复用。GPU 加载失败或转写失败时保留音频顺序回退。下一次录音重新评估。默认闲置 60 秒且队列已排空后退出专用进程，约每 10 秒检查一次。仅 GTK 和麦克风常驻，闲置不保留 ASR 的 GPU 上下文。
- 桌面听写默认使用 Qwen3-ASR-1.7B-hf（与主助手默认 0.6B 模型独立），专用端口 8770，只管理自己创建的进程。已有其他服务占用该端口时拒绝接管。主助手的 8766 服务独立。模型路径可用 `--model` 设置，脚本会读取 config.env，直接运行 Python 时请使用环境变量或参数。
- `--asr-device auto|rocm|cuda|cpu`、`--silence-ms 1200`、`--asr-idle-seconds 60` 可覆盖默认行为。空闲时间 0 表示不自动退出。右键“卸载听写 ASR（释放显存）”仅在录音、预览、识别、收尾均已结束时可用，卸载后下一次录音按需加载，不会停止其他模型。可用 `DICTATION_ROCM_VENV` 指定相同 Python 版本的 ROCm 虚拟环境，也可在「设备与算力」页面设置 ROCm 运行环境、ASR Python 解释器及 CPU 线程。自动选卡使用系统只读 UUID/PCI 元数据，不按驱动索引猜测；尊重显式可见设备限制，未验证的 ROCm 架构默认不尝试。ASR 虚拟环境提供固定版本的 Transformers。
- GPU 就绪时，每约 4 秒对最近最多 8 秒语音做临时预览，实际提交仍按完整分段转写。预览不写入历史，不触发大模型。正式结果先做本地断句、口吃和型号规范化。润色沿用个人配置的模型顺序，默认等候最多 1600 毫秒，超时或关键内容变化时保留本地文本。只粘贴一次，不自动执行撤销。
- 目标窗口、焦点或标题变化，以及停止后继续手动操作时，结果可能改为暂存。右键可复制待取回文字。X11 只能确认粘贴按键已发出，无法保证目标应用已接收。Esc 无法撤回已经发出的段落。
- 右键“记住一处纠错…”可保存短语替换和热词。右键“设置…”可调节 ASR 设备、自动分段、停止收尾时间、空闲卸载、个人热词和 AI 整理。个人偏好 dictation_prefs.json 支持热更新；设置面板写回同一文件，保留已有模型/API 高级设置。`live_preview` 控制预览，`llm_polish.wait_ms` 控制单次等待上限，`coding_mode` 为 auto/on/off。可添加 `"project_hotwords": {"my-project": ["AppRouter", "useSession"]}` 按标题或同次录音前文匹配。标题仅本机匹配。ASR 仅取少量词，避免整表复述。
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

- ASR：`/path/to/models/Qwen3-ASR-0.6B-hf`
- TTS：`/path/to/models/Qwen3-TTS-12Hz-1.7B-Base`

应用仅绑定 `127.0.0.1`，不会暴露到局域网。浏览器使用 WebRTC 回声消除与降噪，并关闭自动增益；后端使用 WebRTC VAD、动态能量阈值和频谱过滤做断句。

### 从听写记录学个人热词（本机）
悬浮球右键 → **设置 → 持续学习**。点「分析历史，生成建议」；可以单选审阅，也可「全选待审核」批量选取，要明确确认才一次性加入词表。全选不包含已有手工热词、重复、无效或已审核词，取消确认不会修改词表；支持清空选择和撤销。周期默认「仅手动」；选每天/每周后，应用运行时在听写空闲才生成建议，不弹窗、不自动改词。周期与审核按钮即时保存，和主设置的“保存/取消”独立。程序没开时不运行，错过的检查会在下次运行空闲时补一次。
- 每次在最近 14 天、最多 400 条已经投递的文本中找重复短词，排除单次出现、现有个人热词与明显的地址/令牌。界面区分“在 ASR 原文出现”和“仅在整理稿出现”；都不是人工正确答案。不读取其他应用中发送或手改后的文本，不新增录音。
- 只发送短词、出现次数、天数及领域给本机已有模型，不发送整句、窗口标题、录音。仅支持 1235 管理、固定 1240 上游的已驻留、空闲、可核对身份的单模型服务。模型离线、忙或回复格式不合格就不采纳，不唤醒模型、不换卡、不走代理或云端。模型只能选择已有词的编号。
- 已确认的词只用于本地 Qwen ASR 的提示，按语境最多选两项，不改全局字面替换规则，不影响正常说 TypeScript。项目的私人学习文件在 `data/dictation-learning/state.json`（用户私有）；删除一条学习效果通过本页“撤销决定”。未保留原始音频或最终人工文本时，不能据此计算准确率或重新训练模型。
- 离线回归：`.venv/bin/python -m pytest -q tests/test_dictation_learning.py`；GTK 按钮测试需要测试显示（可用 Gtk3 Broadway），其余用合成记录和模拟模型，无须 GPU。

### 个人语料及后续 ASR 微调
悬浮球右键 → **设置 → 个人语料**，勾选并保存主设置后才采集主动听写的有效音频。取消不启用，取消勾选即时暂停。默认关闭，不读其他应用、不采待机音频、不上传。试听并确认逐字稿才成为训练资料。暂停、排除、撤回、删除、导出均在设置页；「语料存储」可设置私有目录、挂载点、容量上限、未审核保留天数、数据盘及运行盘留存空间，默认20 GiB、90天、35 GiB及5 GiB；更换目录须暂停采集，不迁移、不删除旧资料。挂载缺失拒绝写入。训练语料只保留本段原始音频和 ASR 原文；实时纠错、双段润色及全文复核均不进入训练标签。可独立执行[训练前离线校对](docs/offline-asr-prelabel.md)，最后按真实音频人工审核。详见 [个人语料操作与快照格式](docs/personal-asr-training.md)。

### 按字数异步整理（可选）
在「AI 整理」选择按字数模式，默认阈值160个原ASR Unicode字符（可调80–320）。说话时ASR继续分段、预览并保留同次原识别短上下文；独立队列达到阈值再整理，优先句尾，单批最多480字，超长单声学段不粗切、保留原稿。短话停止才整理一次；单批5秒上限（依设置），超时或队满使用本地稿，迟到结果不覆盖。停止录音后只对同次完整可用稿发起一次输入尝试，或者选择仅留存手动复制；焦点变化/新录音开始则保存旧次而非自动输入。不额外发送前批上下文或开启第二次全文复核。训练采集仍是 opt-in 的原PCM与原ASR，不含机器整理；文字记录中的批次保留源段序号和原文长度，不能当ASR金标。

### 历史文字的快捷键
悬浮球右键提供最近四次优化文字的预览及完整复制，短句完整呈现、长句保留首尾，不自动粘贴。「设置 → 快捷键」可分别配置录音键和四个历史全局快捷键（新装历史键留空禁用），例如 Ctrl+Shift+1/2/3/4。纯修饰录音键在全部松开时触发，普通主键组合按下触发；按一下开始、再按一下结束。保存热生效；显式启动的 --hotkey 或 DICTATION_HOTKEY 优先。不可与录音键或 Esc 等冲突。键位监测不抢占前台应用，Alt+字母等单修饰组合可能同时触发前台或系统操作，请使用未占用组合。听写期间不复制历史，历史不足不改剪贴板。

### 模型与隐私设置
- 「设置 → ASR 模型」选择 Qwen3-ASR 0.6B 或 1.7B 的 **Transformers HF** 本地完整目录。不支持任意GGUF或其他结构。目录检查实际型号配置、tokenizer/processor 和 Safetensors 文件头、分片和长度；不联网、不加载。保存后下一轮主动听写再应用，--model 或 ASR_MODEL 显式覆盖优先。GPU 自动及手选模式均采用型号与权重大小的保守显存门，加载前复查真实可用显存，加载后余量不足2GiB则卸载听写自己的模型并回退CPU。实际余量会并发变化，不能承诺任何时刻的硬性下限。
- 「设置 → AI 整理」启停、最大等待等；「纠错服务」编辑有序 OpenAI-compatible 后端的地址、模型ID、凭据以及启停和顺序。不显示旧密钥，更换服务地址不会复用原地址的凭据。非回环要求 HTTPS。启用新服务或改址需明确同意其接收语音转写文本（并非原始音频），回环代理也可能继续转发。未联网测试，保存后后续听写使用；禁止自动下载或无授权发送。
- 「设置 → 文本记录」控制是否存转写正文供持续学习。新安装默认关闭；老配置迁移保留原习惯；可显式清理本机正文。最近四次复制始终仅需要内存，不依赖正文日志。个人语料与模型训练各自另行显式开启，历史或训练均不默认开启。
- 模型目录格式依据官方 HF 配置：[0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/blob/main/config.json)、[1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf/blob/main/config.json)。两款配置门禁测试不等于同硬件实测识别质量。
