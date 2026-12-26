# 验证边界
目标是 Linux/X11 桌面的 Qwen3-ASR 听写，不是声称在所有设备上承诺相同准确度或延迟。CPU、CUDA 和特定 ROCm 组合的可用性取决于操作系统、驱动、具体模型文件和依赖版本。

使用公开的人工构造用例，不含个人语料。合成回归中的 FLAC 互操作测试需要系统的 FFmpeg（Ubuntu/Debian 包名 `ffmpeg`，提供 `/usr/bin/ffmpeg`）；日常 ASR、FLAC 保存与回放不因这项测试而依赖 FFmpeg。测试前通过软件管理器安装。
```bash
.venv/bin/python -m pip install pytest  # 仅开发测试需要
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q tests
./dictation.sh --help
./dictation.sh --doctor --model "/path/to/Qwen3-ASR-1.7B"
```
测试只在临时目录创建假数据，不向真实桌面发送按键、不写剪贴板、不调用外部 LLM。诊断通过不等于麦克风或实际桌面输入已经测试。真实测试请手动核对：短句、混合术语、句末，开始/停止、Esc 取消、切换到另一窗口不误粘贴、历史复制准确，并核对设备空闲后是否释放。

如希望复跑真实权重兼容性验收（不自动下载、CPU、需要 ffmpeg 的 libflite 合成语音支持），在 ASR 环境安装测试客户端：
```bash
.venv-asr-hf/bin/python -m pip install httpx
.venv-asr-hf/bin/python -B scripts/smoke_asr.py --model "/path/to/Qwen3-ASR-0.6B"
.venv-asr-hf/bin/python -B scripts/smoke_asr.py --model "/path/to/Qwen3-ASR-1.7B"
```
此测试不访问麦克风，不使用用户历史，权重在测试结束后卸载。

此源码包额外做了以下检查：
- 分别使用真实 Qwen3-ASR-0.6B、1.7B HF 本地权重、CPU 和内存中的合成语音，经过实际 FastAPI worker 完成转写并卸载。只证明入口和权重兼容，不是准确率或速度基准。
- 使用独立的 GTK Broadway 无头显示器实例化和渲染设置面板，核对四个历史快捷键和新装隐私默认值。未在该测试中向用户的真实窗口发送按键或访问麦克风。
- 两款的配置识别、权重文件预检与真实 CPU 路径均验证；不同 GPU/驱动、实际 X11 注入及识别准确度仍需本机实验。量化不在首发支持范围。CPU trainer 是独立实验，见其文档；未接入生产 worker。
公开包不提供用户的音频、金标或评估记录，不从有限测试推导普适识别率。

额外的合成回归覆盖：多设备唯一身份/可见掩码与伪造 sysfs、存储容量/保留/挂载/权限与切换、取消/失败恢复、滚动双段与全文候选、逐路由上下文授权、原稿与机器候选分离、离线校对服务身份及人工审核、学习词表人工确认。CI 工作流仅安装公开依赖并运行合成测试，不下载权重、获取真实音频、连接外部纠错服务或运行训练。离线校对的 HTTP 与身份门禁测试使用合成进程/本机假服务；不宣传未实测的任意模型兼容性。

可选实验训练模块另行验证：
```bash
.venv-asr-hf/bin/python -B experimental/trainer/verify.py
```
这组测试基于人工生成的数据和模拟训练门禁，不等于真实用户模型精度提升。
