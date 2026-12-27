# 桌面听写质量：依据与验证方法

## 1. 已定位的问题与对应修复

| 症状 | 本地证据 | 处理 |
|---|---|---|
| Testchip 被识别为 TypeScript | 错词已出现在原始 ASR 结果，而不是 AI 润色阶段；旧词表默认把浏览器识别为开发窗口并注入 TypeScript | 泛浏览器不再默认注入 Web 术语；个人词表可排序、删除，Testchip 与显存优先；EDA、GPU、Web 专项词仅按明确语境匹配。不设 TypeScript→Testchip 全局替换 |
| 句尾弱音/短音节漏字 | 合成音频复现了最终 VAD 尾部裁剪丢失弱音，以及自动分段后的两帧连续发声可能无法形成最终段 | 手动结束默认继续收音 650 ms（可配），最终段不按 VAD 裁尾。自动分段保留 600 ms。未送入识别器的区域会单独增益复查，原始音频保持不变 |
| 漏段与重试 | 中间识别报错后直接拼接前后文可能改变原意 | 按录音顺序重试可恢复的错误，达到长度限制时拆短重识别。整篇输出保留缺口位置。全部失败时不粘贴占位符 |
| 急需释放 GPU 显存 | 模型服务与主助手/整理模型独立 | 增加手动卸载；录音、收尾、队列、预览、加载期间禁止卸载，卸载完成后按需加载 |

历史记录没有原始音频，不能证明某次“急需使用前”一定是截断；上述机制有合成回归证据，但尚不能量化真实用户的识别提升。

## 2. 已有开源实现提供的依据

- [Handy：audio.rs](https://github.com/cjpais/Handy/blob/main/src-tauri/src/managers/audio.rs) 的 `stop_recording` / `extra_recording_buffer_ms` 和 [settings.rs](https://github.com/cjpais/Handy/blob/main/src-tauri/src/settings.rs) 将停止后的收音缓冲作为独立参数；[issue #2096](https://github.com/cjpais/Handy/issues/2096) 讨论无音频状态下的卸载问题。可借鉴的是明确的录音结束边界、空队列/闲置状态与模型生命周期，不能据此保证本项目用户的具体最优收尾时长。
- [faster-whisper：vad.py](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/vad.py) 的 VAD 默认 `speech_pad_ms=400` 对语音段边界加缓冲，说明保留音频边缘并非本项目特有做法。该参数与本项目的“按键停止后继续收音”含义不同，不应直接等同。
- [Qwen3-ASR 推理入口](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py) 与 [输入处理](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/utils.py) 提供上下文提示机制，但文本 context 不是带硬约束的词典解码器。例如 sherpa-onnx 的 hotword beam search 与此机制不同。提示越泛化越可能引入错误偏置，故使用少量相关热词并保留有效词的独立写法。
- [Qwen3-ASR 官方评测](https://github.com/QwenLM/Qwen3-ASR#evaluation)：公开 BF16 / vLLM / greedy、未强制指定语言的测试中，1.7B、0.6B、Whisper-large-v3 的 AISHELL2 分别为 2.71%、3.15%、5.06%，Fleurs-zh 为 2.41%、2.88%、4.09%；官方表中 1.7B 离线模式平均错误率 2.69%，流式模式 3.33%。这是官方数据集和对应解码配置的结果，不是本地混合中英听写的实测结果，不能据此宣称具体用户准确率。
- [Voxtype](https://github.com/peteonrails/voxtype) 提供原文回退思路。当前项目同样保留 ASR 本地文本，在整理超时、返回空文或请求失败时回退。术语、数字和否定词的保真度通过评测检查，允许模型纠正同音词。

目前没有充分证据支持为了两个误识别案例直接更换 1.7B 模型；优先控制词表偏置、尾部音频和评测口径。

## 3. 个人听写 A/B 验证

1. 在路径权限和用户同意明确的情况下，用户自行朗读并仅在本机保存同一批无隐私的短音频。覆盖中英混说（Testchip/TypeScript 对照、显存、前文等合法词）、句尾轻声与停止按键、停顿自动分段、噪声和无语音对照。每类至少多条，不使用测试结果反向修改同一评测集。
2. 保存朗读目标文本、实际声学录音及停止事件时间。在固定 ASR 模型、设备、语言和推理配置下，对同一 PCM 比较旧/新词表及分段策略；录音边界的 A/B 需使用带停止事件时间的连续原始录音，不能只用已经裁切好的句子。先关润色定位 ASR，再开启原有润色比较最终结果。
3. 分别统计中英文字符错误率 CER、英文词错误率 WER、Testchip/TypeScript 等专项词的命中及误替换率、末词完整率、噪声误触率、端到端停止至输入延迟（中位数及 P95）、显存峰值和卸载后显存变化。手动卸载/再加载单独测试，无其他模型时与有其他模型时分别验证，不能杀死非本服务进程。
4. 保持目标文本人工核对，保留逐条对照而非只报平均值。观察正确 TypeScript 被改成 Testchip、反向替换以及漏字/幻觉是否增加。实际用户验证数据仅本机分析，不上传原始声音。

离线合成回归入口：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_dictation.py
```

真实音频、显存与延迟对比另需设备和用户授权；合成回归及 GTK 无头测试不等同于实际识别准确率测试。

## 4. 原始 ASR 评测工具

`scripts/eval_raw_asr.py` 仅评估 worker 的原始 `text` 响应，不运行文本纠错、润色或注入。32 条对照朗读模板见 `docs/raw_asr_manifest.template.json`，覆盖 EDA、GPU、网页开发、通用对话、术语正负例、混合术语、弱尾音和长句。模板不含音频；用户自行录制愿意用于评测的内容，保存为 16 kHz 单声道 PCM16 WAV，修改 manifest 的相对路径。需要比较分段时，根据实际音频填写 `cuts_ms`（递增毫秒时间；不含头尾），不要凭脚本猜测真实停顿。

默认只验证 WAV 与 manifest 并显示计划，完全不访问网络或模型：

```bash
.venv/bin/python scripts/eval_raw_asr.py /path/to/manifest.json
```

明确使用已加载的本机 ASR 时（请确保 endpoint 是有意选择的专用测试实例，避免影响正在使用的听写服务），需要自己显式开启请求：

```bash
.venv/bin/python scripts/eval_raw_asr.py /path/to/manifest.json \
  --prefs dictation_prefs.json --run --endpoint http://127.0.0.1:TEST_PORT \
  --output /path/to/new-report.json
```

未指定 `--prefs` 使用默认词表；指定后只采用热词、纠错规则的提示词、项目词表和语境模式，忽略模型密钥、URL 等其他配置。程序不负责启动、加载、卸载或下载模型，不开启麦克风，禁用网络代理、重定向和非 loopback 地址。输出是新建的 0600 JSON 文件（不覆盖已有文件），包含输入PCM哈希、原文、原始转写、每次输入context、耗时、专项术语命中/误替换、中文CER（汉字序列）、混合token错误率（汉字按字、拉丁词和数字按词/数字）、末词错误率和聚合结果。该 token 划分并非特定模型的 tokenizer，适合固定规则横向比较，不与其他论文的 WER 直接等同。

比较方案：

| 模式 | 音频 | 上下文 |
|---|---|---|
| no_context | 完整同源 PCM | 无额外 context |
| current | 同一 PCM | 当前精简词表（前6词）与短前文 |
| domain | 同一 PCM | 人工指定的领域热词与短前文 |
| segmented_no_context | 按 cuts_ms 切分同一 PCM，无重叠 | 无 context |
| segmented_current | 同样切段 | 当前前6热词与短前文 |
| segmented_full_context | 同样切段 | 领域词及受 worker header 预算限制的更完整前文 |

逐段前文来自所用方案自己已经输出的原始转写，而非人工真值。实测报告仅记录本机处理过的文本，请自行妥善保管。模拟执行支持 `--mock-responses mock.json --output new-report.json`，其中 JSON 结构为 `{"样本id":{"方案名":["第一段模拟输出","第二段模拟输出"]}}`；报告明确标记 `mock_simulated`，不会冒充真实识别结果。真实模式前后检查同一 worker /health，要求已加载且模型身份未变化；报告仅保存模型名/设备/精度/后端，不暴露磁盘完整路径。分段对比单独输出 paired_segmented_subset，只比较具有 cuts_ms 的同一批样本；全音频结果为 full_all_cases，不能把两组不同样本的汇总直接相比。不指定真实或模拟模式即 dry-run，且不会自行从其他服务查找模型。

## 5. 模型与个人声音适配：候选，不是本地实测结论

- [Open VN Table 7](https://arxiv.org/html/2612.14803v1) 给出的综合/对话/中英混说/领域测试错误率：FireRedASR2-AED **8.00 / 11.11 / 6.93 / 3.75%**，Qwen3-ASR-1.7B **9.36 / 13.85 / 7.51 / 3.75%**，FunASR-Nano **10.86 / 15.88 / 8.47 / 4.54%**，MiMo-V2.5-ASR **9.96 / 14.81 / 7.45 / 3.67%**。这些是该研究的统一测试口径，非本机或本用户场景；MiMo 的实际可部署权重与环境尚未确认。
- [FireRedASR2S 官方四普通话测试集](https://github.com/FireRedTeam/FireRedASR2S#evaluation) 平均错误率分别为 8B+ LLM 2.89%、1B+ AED 3.05%、Qwen 1.7B 3.76%。[FireRedASR2-AED 权重目录](https://huggingface.co/FireRedTeam/FireRedASR2-AED/tree/main) 文件约 4.73 GB（磁盘权重大小，不等于 GPU 显存）。若以后愿意进行真实 A/B，可优先验证 AED 的中英混说和术语能力，但当前既不下载也不替换 Qwen。
- 不换 ASR 也可评估 VAD：[FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD) 为约 0.6M 参数的独立模型。作者在 FLEURS-VAD-102 的 9443 条多语言测试中报告 FireRed / Silero / WebRTC F1 为 97.57 / 95.95 / 52.30，漏检率为 3.62 / 3.95 / 64.15%。这是作者数据、配置和 VAD 指标，不是本用户的 ASR 错误率；应在同一 Qwen 模型、同源连续音频上比较端点完整率及延迟，不应默认替换当前 VAD。
- [FunASR CAM++](https://github.com/modelscope/FunASR/blob/main/docs/speaker_emotion.md) 主要用于说话者身份识别；[Google Personal VAD](https://research.google/pubs/personal-vad-speaker-conditioned-voice-activity-detection/) 侧重说话者条件化语音活动检测。这些机制可以帮助区分用户和环境中其他人说话，但不是自动学习用户发音的 ASR 解码器。当前 Qwen `transcribe` 不提供声纹 embedding 接口。
- 若需真正学习个人口音或专业术语，考虑 [Qwen3-ASR 官方 SFT](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md) 的有监督标注训练。另有 [ASR 个性化 LoRA 研究](https://www.isca-archive.org/interspeech_2024/joseph24_interspeech.pdf) 报告平均相对 WER 改善约20%，但其模型、语料和实验设置不同，不可外推 Qwen 或本用户。适配前应先取得足量、准确、用户主动提供且同意用于训练的语音/转录对，保留未参与训练的测试集。此前历史文件仅有转写，不存在用于声学适配的历史原始录音；不为此默认开启持续录音保存。

## 6. 解码长度上限保护

当前 worker 的最终解码原先固定256新token。较长、语速较快的语音也可能在音频完整、但生成达到限制时丢失句尾。现保留短段256，随音频长度保守增加（12 token/s、按32取整，最多512）；预览仍为48且不重试。最终生成若实际用满限额且生成区末token不是 EOS，只尝试一次512上限重试；再次命中限制则明确报告 ASR_TRUNCATED，不将不完整文本自动提交。正常短句 EOS 停止行为不变，未据此添加未经校准的自动模型选择、增益、降噪或音质算法。没有开启原始录音留存。

Worker 日志新增匿名技术元数据：音频时长、RMS、峰值、削波比例、生成token数、EOS、长度命中、重试和请求耗时。日志不写PCM、原文、上下文或窗口标题。代码通过无真实GPU的生成模型 stub 验证长度预算、生成区与提示区EOS的区别、重试上限；尚未在用户真实语音上量化收益。代码在磁盘生效，活动服务未主动重启。
