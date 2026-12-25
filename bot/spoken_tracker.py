"""SpokenTracker：跟踪本轮助手回复里**真正被 TTS 念出来**的文本。

barge-in（用户插话打断）时，模型已经生成的完整回复并没有被听到；如果原样
留在对话历史里，下一轮模型会接着没人听过的内容往下说。打断时应把最后一条
assistant 消息截断成“已念出的部分”——本类就是那个事实来源：

- LLMFullResponseStartFrame → reset()（新一轮回复开始）
- 每句音频完整送出（_flush_audio 非丢弃路径）→ add(句子文本)

output_proc 负责写入，session 的打断处理读 .spoken 做历史截断。
"""

from __future__ import annotations


class SpokenTracker:
    def __init__(self) -> None:
        self._parts: list[str] = []

    def reset(self) -> None:
        self._parts.clear()

    def add(self, text: str | None) -> None:
        if text and text.strip():
            self._parts.append(text.strip())

    @property
    def spoken(self) -> str:
        return "".join(self._parts).strip()
