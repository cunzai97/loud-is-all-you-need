# bot/ · Pipecat 版语音会话服务

用 [Pipecat](https://github.com/pipecat-ai/pipecat) 替换 `app/main.py` 里手写的语音会话循环，
模型资产（ASR / TTS worker、参考音频、记忆库、设置）全部复用，前端旧协议保持不变。

**默认已合并进主进程**：`app.main`（8765）继续负责页面 + `/api/*`，但 `/ws` 交给
`bot.session.serve_voice_socket`，也就是下面的 Pipecat 流水线。开关是 `config.env`
里的 `VOICE_ENGINE`（`pipecat` 默认 / `legacy` 回退旧实现，改完重启服务即可）。

```
浏览器(static/app.js)  --旧 JSON/PCM 协议-->  app.main /ws
                                              └─ Pipecat pipeline ─┬─ ASR worker 8766
                                                                  ├─ LLM (OpenAI 兼容)
                                                                  └─ TTS worker 8767/8768
```

Pipecat 装在主虚拟环境 `.venv` 里（见下面“安装”），所以单进程就能跑完整链路；
`.venv-pipecat` 只留给不装 torch 的独立调试进程 `scripts/start-bot.sh`（8769）。

## 安装

主进程用的 `.venv` 里追加 pipecat（**不能用 `uv pip install pipecat-ai` 直接装**：
依赖解析会把 protobuf / numpy / soxr / onnxruntime 一起降级，可能带崩 torch 那套）：

```bash
uv pip install --python .venv/bin/python --no-deps pipecat-ai==1.10.0 openai==3.14.0 \
  loguru==0.7.3 nltk==3.10.3 docstring-parser==0.18.0 resampy==0.4.3 loudness==0.2.0 \
  num2words==0.5.14 aiohttp==3.14.3 multidict==6.8.0 yarl==1.24.5 propcache==0.5.2 \
  aiosignal==1.4.0 aiohappyeyeballs==2.7.1 frozenlist==1.8.0 jiter==0.17.0 sniffio==1.3.1 \
  httpx2==2.13.0 httpcore2==2.13.0 truststore==0.10.4 defusedxml==0.7.1 docopt==0.6.2

# 一次性：Pipecat 的句子切分需要 NLTK 数据，缺失时首句合成会直接报错
# （带代理的网络可能需要 NLTK_ALLOW_PROXIED_URLOPEN=1）
.venv/bin/python -m nltk.downloader punkt_tab
```

独立调试进程（不装 torch，用 `.venv-pipecat`）：

```bash
python3 -m venv .venv-pipecat
.venv-pipecat/bin/pip install 'pipecat-ai==1.10.0' 'fastapi' 'uvicorn[standard]' 'httpx'
.venv-pipecat/bin/python -m nltk.downloader punkt_tab
./scripts/start-bot.sh                       # 读 config.env，监听 127.0.0.1:8769
```

联调时打开 <http://127.0.0.1:8765/?ws_port=8769>，页面会把 WebSocket 指到独立进程
（不带参数走同源 8765）。

没有空闲显存时，可以用假 worker 跑通流水线：

```bash
.venv-pipecat/bin/python -m bot.dev_stub      # 8771 假 ASR / 8772 假 TTS，不占 GPU
ASR_SERVICE_URL=http://127.0.0.1:8771 \
INDEX_TTS_SERVICE_URL=http://127.0.0.1:8772 \
BOT_PORT=8769 .venv-pipecat/bin/python -m bot.app

.venv-pipecat/bin/python -m bot.dev_e2e       # 连 /ws 跑语音轮次、打字轮次、打断
```

## 流水线

```
transport.input
  → LegacyInputProcessor     (电平表、打字文本、打断/清空)
  → HttpAsrProcessor         (VAD 分段 → POST ASR worker → 转写 + 轮次完成标记)
  → LLMUserAggregator        (Silero VAD + 轮次策略，聚合用户输入)
  → MemoryRecallProcessor    (召回记忆，插到上下文开头)
  → LLM (OpenAI 兼容)
  → EmotionScriptProcessor    (解析结构化输出 → 逐句 EmotionTextFrame + 干净的 assistant_delta)
  → WorkerTTSService         (整句 POST 到 TTS worker，带情绪参数，WAV 流式下发)
  → LegacyOutputProcessor    (按句合成 audio 消息、stop_audio、idle 状态机)
  → transport.output
  → LLMAssistantAggregator   (把助手回复写回上下文 + 落库记忆)
```

### 轮次判定（与 Pipecat 默认不同）

请求/响应式 ASR 拿不到流式中间结果，所以**不用 Smart Turn**：

- 起跳：Silero VAD（与旧版 EnergyVAD 的 800ms 静音阈值对齐，`stop_secs=0.8`）。
- 结束：`HttpAsrProcessor` 在 ASR 往返回来后发 `UserTurnCompleteFrame`，
  `AsrTurnStopStrategy` 据此结束轮次——保证文本先入聚合、再结束轮次。
  - 停顿续说：判定“上一段 ASR 还在路上”时保持同一轮次，多段转写按序并入。
  - 填充词/空转写：只发 `dropped=True` 标记，聚合为空，LLM 完全不跑。
  - 兜底：聚合器 `user_turn_stop_timeout=8s`（ASR 卡死时强制结束）。

### 旧协议兼容点

| 旧协议消息 | 新实现位置 |
| --- | --- |
| `hello` | `bot/app.py`（用 worker `/health` + 参考音频探测） |
| `state` | `listening`/`speaking` 在输出处理器，`transcribing` 在 STT 处理器，`thinking` 在文本处理器 |
| `level` | `LegacyInputProcessor`（RMS × 12，上限 1.0，与旧版一致） |
| `transcript` | STT 处理器（ASR 往返后）与输入处理器（打字） |
| `assistant_delta` / `assistant_done` | `EmotionScriptProcessor`（TTS 会消费文本帧，所以必须放在 TTS 之前） |
| `audio` | 输出处理器按句缓冲 PCM → WAV（24kHz），带句文本、TTS 首音频时延；模型给了情绪时额外带 `emotion` 字段 |
| `stop_audio` | 输出处理器收到 `InterruptionFrame` |
| `error` | 各处理器异常 + `ErrorFrame` |

## 结构化输出 + 逐句情绪（EMOTION_SCRIPT，默认开）

让模型按固定格式回答，每句话自带语气描述，逐句送进 TTS worker 的情绪模块：

```json
{"say":[{"emotion":"轻声安慰","alpha":0.6,"text":"抱抱你，没关系的。"},
         {"emotion":"温柔陪伴","alpha":0.5,"text":"我就在这儿陪着你。"}]}
```

- 协议拼在用户系统提示词后面（`bot/emotion_proc.py: EMOTION_SCRIPT_PROMPT`），
  `/no_think` 仍然留在最后一行；设置里的提示词本身不动。
- **字段顺序必须是 emotion → alpha → text**：解析器边收边解，
  `text` 的右引号一到就成句送合成，不用等整个 JSON（所以首句延迟不增加）。
- 模型不守格式时自动降级：开头不像 JSON 就整段按纯文本直通（等同旧行为），
  JSON 中途崩了就尽力抠出完整句子，最后实在不行把半截内容当一句话念。
  无论哪种情况都不会把 JSON 念出来，也不会写进上下文/记忆（上下文里存的是朗读文本）。
- `emotion` 直接作为 IndexTTS-2.5 的 `emotion_text`（worker 会包成
  “说话风格要求：… + 要表达的内容：…”交给它的 Qwen 情绪模块），`alpha` 夹到 0.35~0.95；
  某句没有情绪描述时回退到设置里的 `tts_instruction`。CosyVoice3 没有逐句情绪参数，
  emotion 只拼进 instruction。
- 前端 `audio` 消息里的 `emotion` 会显示在状态行（“语气 · 轻声安慰”）。
- `EMOTION_SCRIPT=0`（config.env 或环境变量）可关掉，回到纯文本直通。

## 设计上的坑（改代码前先看）

- `UserTurnCompleteFrame` 必须是普通 `Frame`，不能是 `SystemFrame`：
  Pipecat 的处理队列是优先级队列，系统帧会插队到先入队的 `TranscriptionFrame`
  之前，导致“先结束轮次、后拿到转写”，聚合为空、LLM 空跑。
- 不能给 `settings.extra` 塞未知请求参数：基类会把它们当 `create(**kwargs)`，
  OpenAI SDK 直接报 unknown argument；要用 `LocalOpenAILLMService` 走 `extra_body`。
- 记忆注入必须**合并到开头那条 system 消息**里，不能新增 system 消息：
  本地 llama.cpp 上的 Qwen 模板只允许开场一条，多一条整个请求 500
  （`System message must be at the beginning`），旧版能跑是因为写死了两条。
- `user_turn_stop_timeout` 要比默认 5s 宽（ASR 往返 + 网络），否则会提前截断。
- 该模块不 import `app.main`（那里在模块级 import torch；单进程模式下由 `app.main`
  反向 import 本模块，**不能成环**）；只依赖 `app.config_store` / `app.memory` / `app.settings`。
- 慢速 HTTP TTS 必须自己给音频上下文续命：`stop_frame_timeout_s` 是“队列空闲多久
  算这句结束”，而合成期间队列本来就是空的，基类会以为这句没声音、提前收尾
  （音频到达也进不了已关闭的上下文，表现为“首句没声音”）。
  `WorkerTTSService._with_keepalive` 在等 worker 的同时周期性
  `_refresh_audio_context`，把 `stop_frame_timeout_s` 压到 0.5s 也能保住音频。
- `reuse_context_id_within_turn=False`：默认整轮共用一个音频上下文，多句会被并进
  同一个 `audio` 消息（文本只留最后一句）。改成每句一个上下文后，每句都有自己的
  `TTSStartedFrame`，输出侧才能逐句下发（各自文本/情绪/时延），首句也能更早出声。
- 结构化模式下 `assistant_delta` 由解析器自己发，`LegacyTextProcessor` 的首字打点
  也要自己补（否则 `assistant_done.latency_ms` 恒为 0）。

## 尚未支持

- `models.tts_engine = "qwen3"`：Qwen3-TTS 在旧主进程内进程内运行，本服务只支持
  `indextts2_5` / `cosyvoice3` 两个 worker 引擎（会发 `error` 提示改设置）。
- 流式 ASR（FunASR 2-pass 中间结果）、Smart Turn、嵌入记忆都还没接。
- TTS worker 是整句请求/响应，没有文本级流式；句子按 TTS 服务切好后依次合成下发。

## 真机实测（V100，2026-09）

ASR / IndexTTS-2.5 worker + 真 LLM（OpenAI 兼容端点）跑通，一轮多句的实测：

| 环节 | 耗时 |
| --- | --- |
| ASR（Qwen3-ASR-0.6B，含 HTTP） | 0.12～0.7s |
| LLM 首字 | 0.9～4.5s（后端不稳定时会到十几秒，与本服务无关） |
| 单句 TTS（IndexTTS-2.5，fp16+torch.compile） | 1.5～3.2s/句 |
| 下行音频 | 24kHz 单声道 PCM16 WAV，逐句下发，带句文本/情绪/首音时延 |

流水线级错误（LLM 500、TTS worker 挂掉等）会转成旧协议 `error` 消息；
打断导致的 “TTS context completed with no audio” 属正常现象，已过滤。

## 人设与“越聊越像机器”

指两个地方，改前先看：

1. **人设提示词**在 `app/config_store.py: DEFAULT_SYSTEM_PROMPT`（默认“小鱼”，
   口语、先接情绪再讲内容、不许提 AI/模型/助手、不许客服式道歉）。
   设置页里用户自己的提示词会覆盖它，留空则用内置这份。
2. **记忆召回会自我强化**：以前它把“抱歉让您有这种感觉”“我毕竟是 AI 助手”这类
   旧回复当参考资料喂回去，模型就照着说，越聊越机器人。
   `app/memory.py` 现在在召回阶段跳过两类：短寒暄（user 文本 < 5 字）和
   助手回答里带 AI/致歉腔的轮次（`_POISON_PATTERNS`），召回提示词也写明“别照搬句子”。
   数据本身不删，只是不参与召回。

换人设、换名字只需改那段提示词（或让用户在设置页写）。

## 回退旧实现

`config.env` 里把 `VOICE_ENGINE` 改成 `legacy`（或删掉，默认值仍是 `pipecat`），
`systemctl --user restart local-voice-ai` 就能回到 `app/main.py` 里原来的 `VoiceSession`；
pipecat 装坏了也会自动回退并打印一行警告到日志。

## worker 懒加载与 503

worker（ASR 8766 / IndexTTS 8767 / CosyVoice 8768）刻意懒加载：服务起来时
`loaded=false`，不占显存；ASR 闲置 30 分钟还会被卸载。旧主进程 app.main 里有
`ensure_asr_loaded` / `ensure_tts_loaded` 处理这件事，但 `/ws` 走 Pipecat 流水线
时不经过那层，于是"刚重启服务"或"ASR 被闲置卸载"之后的第一句会撞

    语音识别失败：HTTPStatusError: Server error '503 Service Unavailable'

`bot/worker_load.py` 补上同一套语义：

- 用户一开口（VAD start）就后台并行预热 ASR + 当前 TTS worker，让加载和说话重叠；
- 真收到 503 时强制 `/load` 再重试一次（ASR 在 `bot/stt.py:_flush`，TTS 在
  `bot/tts.py:run_tts`），兜住"预热没赶上"和"会话中途被卸载"；
- 模型路径不写死：从 worker 自己的 `/health`（`model` / `model_dir`）里取。

TTS 的加载也要走 `_with_keepalive`：`stop_frame_timeout_s=0.5`，加载几十秒的
话音频上下文会被判成"没声音"提前收尾。首句实测：IndexTTS 冷启动约 40s
（torch.compile），正好和 LLM 首 token 的时间重叠；ASR 冷启动约 1s。

## 换参考音频不生效？IndexTTS 的路径缓存

IndexTTS-2.5 内部按参考音频的**路径字符串**缓存说话人条件
（`indextts/infer_v2_5.py`：`cache_spk_cond` / `cache_spk_audio_prompt` /
`cache_s2mel_style` …）。而本地参考永远落在同一个 `reference.wav` 上：
重新导入只换了文件内容、路径没变，于是缓存命中，声音还是旧的——
页面上看着"导入成功 / READY"，听起来却没换。

`workers/index_tts.py: invalidate_prompt_cache()` 现在按 `(路径, mtime, 大小)`
判断参考是否真变了，变了就先清掉这些缓存再合成。实测（同一路径先放 A 再换成 B，
不重载模型）：合成结果的中位 f0 从 249 Hz 变成 314 Hz，和直接用 B 的 309 Hz 一致，
说明换参考已经即时生效。

qwen3 与 CosyVoice3 两条路没有这种路径缓存，不受影响。

## 情绪为什么"一惊一炸"：IndexTTS 的文本情感模式

IndexTTS-2.5 内部的 `QwenEmotion`（`indextts/infer_v2_5.py`）是一个**文本情感分类**
模型，不是听懂指令的模型。原来的写法把

    说话风格要求：有点委屈
    要表达的内容：诶，怎么突然冲我发火呀，我哪儿又惹你不高兴啦？

整段交给它，它会主要给**正文**分类，我们写的语气被完全忽略。实测这句判成
`angry 0.85`（乘上 alpha 0.6 后仍有 0.51 的怒气），而下一句正文平和又回到
`calm 1.0` —— 听感就是"一惊一炸"。日志里 `angry 0.85` / `surprised 0.8` /
`happy 0.9` 都出现过，全部由正文里的"发火""太棒了"这类词触发。
官方文档也提示：文本情感模式 alpha 建议 ≤0.6，超过 0.8 会出现断句不自然、音高突变。

**现在的做法**：`bot/emotion_map.py` 把 LLM 给的语气词映射成 8 维情感向量
（顺序 `[高兴, 愤怒, 悲伤, 恐惧, 反感, 低落, 惊讶, 平静]`），`bot/tts.py` 的
IndexTTS payload 直接发 `emotion_vector`，幅度压在 0.1~0.55，底色是
"平静 0.45 + 一点高兴"；`emotion_alpha` 固定 1.0（向量即最终强度）。
给了向量后模型不再使用参考音频的情绪（`emo_audio_prompt` 置 None），音色仍来自
`spk_audio_prompt`，所以像"剧台词"这种表演腔很重的参考音频，也能只取音色不取演技。
`app/speech.py`（legacy 路径）同样改成发向量。

想调音色情绪，改 `bot/emotion_map.py` 里的 `_RULES` / `BASE_VECTOR` 即可；
临时回到旧的文本判定模式可以设 `INDEX_TTS_EMOTION_MODE=text`。
