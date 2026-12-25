from __future__ import annotations

from dataclasses import dataclass, field

from pipecat.frames.frames import AggregatedTextFrame, Frame


@dataclass
class EmotionTextFrame(AggregatedTextFrame):
    """已切开的一句朗读文本 + 情绪提示（LLM 结构化输出解析产物）。

    继承 AggregatedTextFrame，是为了直接走 TTS 服务的正常入口
    （TTSService.process_frame -> _push_tts_frames），这样 TTSStarted/Stopped、
    打断、assistant 上下文聚合等基类行为全部照旧。
    emotion 为空时由 TTS worker 自己从内容推断。
    """

    emotion: str = ""
    alpha: float = 0.6

@dataclass
class UserTurnCompleteFrame(Frame):
    """标记一次用户输入（语音或打字）已经完整提交。

    由 STT processor（ASR 往返完成后，无论文本是否为填充词）或
    输入 processor（打字文本）推送；轮次停止策略据此结束用户轮次。

    注意：这里必须是普通 Frame，不能是 SystemFrame。系统帧在 pipecat 的
    处理队列里优先级更高，会插队到同一处理器里先前排队的 TranscriptionFrame
    之前，导致“先收到轮次结束、后收到转写”的错序（聚合为空、LLM 空跑）。
    """

    text: str | None = None
    dropped: bool = False
    latency_ms: int | None = field(default=None)

    def __str__(self):
        return f"{self.name}(text: [{self.text}], dropped: {self.dropped})"
