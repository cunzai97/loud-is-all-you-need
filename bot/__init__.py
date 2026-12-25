"""Pipecat 语音会话包。

在 pipecat 1.10 流水线之上实现旧版 /ws 协议（静态页面协议保持不变）：
- 输入：16kHz PCM16 二进制帧 + JSON 控制消息（text/interrupt/clear/playback_*）
- 输出：state / level / transcript / assistant_delta / assistant_done / audio / stop_audio / hello
"""
