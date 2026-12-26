# 个人 ASR 语料：采集、人工标注和训练快照

## 1. 日常使用

从麦克风悬浮球右键进入「设置 → 个人语料」。首次默认关闭：
- 勾选并点击主设置保存后，下一轮主动录音才纳入采集。勾选后取消/Esc 不启用；可以随时取消勾选即时暂停，不会抹掉旧样本。
- 仅主动开启、正常结束、有效识别且已投递/暂存的片段才保存。语音模型用于即时识别的原有预卷不变；采集额外精确计算并裁除所有按键前的待机 PCM。原识别文字可能对应未裁剪的输入，不能当成标签，试听时以真实保存的音频为准。
- 录音过程中尚未保存。选择取消、关闭程序或未正常收尾，本轮还在内存的音频不落盘。不会复制基线32条测试数据，不读取其他应用的编辑后正文。
- 「审核音频样本」选择待核对片段并试听；编辑真实逐字稿，保留实际说出的口癖、标点、技术词和数字。勾选已确认后再点「确认真值」。未确认稿默认为空；可主动复制原 ASR 文字或独立离线校对候选作为编辑草稿。必须试听该样本后才能人工明确确认逐字稿。实时整理、双段纠错、全文润色与目标应用改稿均不作为训练文字。
- 「排除」不用于训练；「撤回」将状态退回待核对，保留人工历史版本；「删除样本」要求另行确认并会删除选中的音频、数据及审核版本。既有导出快照保留用于追溯，失效快照不能重新训练。审核/撤回/导出操作即时生效；首次开启采集则必须通过主设置的“保存”明确确认。

词表建议仍在「持续学习」页。它与语音训练不是同一件事：词表可即时改善提示；人工音频训练资料只有达到足量后才用于独立候选模型微调。先累计约0.5–1小时人工确认有效音频做小规模试验，较认真验证建议3–5小时，并覆盖不同场景与术语。只有严格比对冻结独立评测后才考虑切换模型，不自动开始训练、不自动替换当前 ASR。

## 2. 存储及权限

在「语料存储」可配置专用绝对路径，默认 `$XDG_DATA_HOME/local-voice-ai/personal-asr-training/`（未设置 XDG 时使用 `~/.local/share/`）：
- `dataset.sqlite3`（SQLite schema version 1，单实例事务）。
- `audio/<32hex-id>.flac`：16,000 Hz、单声道、PCM_16、无损 FLAC，libFLAC 使用可寻址内存流写完长度/校验元数据。
- `exports/<snapshot-id>/{train.jsonl,validation.jsonl,manifest.json}`：原子发布且不覆盖旧快照。
- 同项目 trainer/ 可能预先存在，不代表用户已打开采集。目录/音频/数据库/快照权限分别为0700/0600。挂载不存在、权限不符、未正确落在指定挂载点时拒绝采集，不退回根盘。

默认总容量上限20 GiB、数据盘至少保留35 GiB可用、运行盘和根盘至少5 GiB可用。容量、预留空间和未审核保留天数均可配置；保存策略不会立即清理已存档，改目录须暂停并等待后台写入完成。旧目录保留不动，不自动迁移或启用新库。
待核对、从未人工决定的样本滚动保留90天，并在达到上限时按最旧顺序清理，已审核（包括后续撤回或排除）的样本永久保护，不会自动清理。未知文件和原已有文件不参与自动删除。容量不足且无可清样本时暂停采集，需用户重新启用。待结算音频为有界 RAM 队列和后台落盘，不增加解码至上屏链路的磁盘/压缩等待时间。极长连续听写、排队过多、无有效识别或故障退出可跳过部分录音；状态会提示上限或保存失败。

## 3. schema 与冻结快照

`samples`：id/session_id、session_started_at/created_at（Unix秒）、pcm_sha256（被裁剪后的16位小端单声音频字节）、flac_sha256、duration_ms、preroll_trimmed_ms、audio_bytes、raw/after_rules/candidate/delivered/delivery/polish_status、review_status（pending/confirmed/excluded）、gold/gold_revision/protected、split。
`revisions`：sample_id/revision/changed_at/decision/gold。使用 SQLite JSONL 导出仅取当前明确 confirmed 的 gold。候选从不成为默认 gold。新采样本的 `after_rules/candidate/delivered` 留空，仅 `raw` 保留源 ASR 正文；旧行保持兼容。`capture_meta` 可记录新样本的源段序号和 raw-only 标记。训练前候选与实时纠错完全独立，见[离线校对](offline-asr-prelabel.md)。

导出：
```json
{"audio":"/path/to/private/corpus/audio/<id>.flac","text":"language Chinese<asr_text>人工确认真实逐字稿"}
```
同一 session start 的UTC半小时组稳定落在 train 或 validation（哈希分组约80:20，并非小样本精确比例）。同 PCM SHA 去重，快照中相同归一化逐字稿只保留一次，确保重复音频/完全相同复读不跨集合。固定原32条独立评测不在本库。
`manifest.json` 包含 schema/source、split_policy、original_32_holdout、counts、duration_ms、skipped_duplicate_text、file_sha256（两份JSONL原始字节），以及 samples（id/session_id/session_started_at/created_at/pcm_sha256/flac_sha256/duration_ms/preroll_trimmed_ms/gold_revision/split/audio/gold）。
训练程序应核验当前金标授权版本，`Dataset.assert_export_current(manifest)` 可在新训练开始前拒绝撤回、更新或删除样本的旧快照。空训练/验证集合不满足正式训练条件；继续多时段采集。

## 4. 可复现 HIL 边界

```sh
.venv/bin/python -m pytest -q tests/test_dictation_training_data.py
```
GTK按钮测试需测试显示（GTK3 Broadway即可），使用人工合成PCM和独立临时数据库。实际数据盘合成往返验证包含 soundfile/FFmpeg 解码、逐字节 PCM 对比、SHA、文件权限和独立训练/验证快照；不接触用户录音、真实32条评测，不启动训练或 GPU。
