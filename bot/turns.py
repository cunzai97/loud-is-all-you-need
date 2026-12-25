from __future__ import annotations

from loguru import logger

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.transcription_user_turn_start_strategy import (
    TranscriptionUserTurnStartStrategy,
)
from pipecat.turns.user_stop.base_user_turn_stop_strategy import BaseUserTurnStopStrategy

from .frames import UserTurnCompleteFrame


class AsrTurnStopStrategy(BaseUserTurnStopStrategy):
    """用户轮次结束策略：以 ASR 往返完成（或打字提交）为准。

    请求/响应式 ASR 下，转写文本只能在用户停说之后拿到，所以轮次结束
    不能靠 VAD 停顿或 Smart Turn 的音频预测，而是等转写本身：最后一段
    ASR 结果带 TranscriptionFrame.finalized=True（STT processor 发），或是
    打字输入提交。无文本的轮次（空转写/填充词/ASR 失败）用
    UserTurnCompleteFrame 结束。

    为什么不用单独的“轮次完成”帧承载有文本的情况：聚合器在处理打断时
    会重置自己的处理队列，刚入队、还没被处理的普通帧会被丢掉，于是
    “转写已到但结束帧被丢”就会把这一轮的文字合并到下一轮。把结束信号
    放在同一条 TranscriptionFrame 上就不存在这个空窗。

    兜底：若 ASR 卡住，聚合器的 user_turn_stop_timeout（默认 5s，无语音
    活动）会强制结束轮次。
    """

    async def process_frame(self, frame: Frame) -> ProcessFrameResult | None:
        if isinstance(frame, UserTurnCompleteFrame):
            logger.debug(
                f"user turn complete (dropped={frame.dropped}, text={frame.text!r})"
            )
            await self.trigger_user_turn_stopped()
            return ProcessFrameResult.STOP
        if isinstance(frame, TranscriptionFrame) and frame.finalized:
            # 最后一段转写：聚合器已经先把文本收进聚合，再轮到策略，
            # 所以在这里结束轮次不会把文字漏掉。
            logger.debug(f"user turn complete (text={frame.text!r})")
            await self.trigger_user_turn_stopped()
            return ProcessFrameResult.STOP
        return ProcessFrameResult.CONTINUE


class TypedTurnStartStrategy(TranscriptionUserTurnStartStrategy):
    """打字轮次的开场策略：开启轮次（仍然可打断）但不广播
    UserStartedSpeakingFrame。

    默认的 TranscriptionUserTurnStartStrategy 会广播 UserStartedSpeakingFrame，
    输出处理器会把它当成“开始聆听”，打字时前端就会闪一下 listening；
    语音轮次里这个帧由 VAD 策略负责发，不需要重发。
    """

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, TranscriptionFrame):
            await self.trigger_user_turn_started(enable_user_speaking_frames=False)
            return ProcessFrameResult.STOP
        if isinstance(frame, InterimTranscriptionFrame) and self._use_interim:
            await self.trigger_user_turn_started(enable_user_speaking_frames=False)
            return ProcessFrameResult.STOP
        return ProcessFrameResult.CONTINUE
