from __future__ import annotations

from typing import Any

import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()

# 与旧版一致的电平表公式：RMS * 12，上限 1.0。
_LEVEL_GAIN = 12.0


class LegacyInputProcessor(FrameProcessor):
    """输入侧旧协议桥接。

    - InputAudioRawFrame：计算电平 -> {"type":"level"}，音频原样下传。
    - InputTransportMessageFrame（客户端 JSON）：
        text      -> TranscriptionFrame(finalized=True)（打字轮次，同时开始和结束）
        interrupt -> InterruptionFrame（取消进行中的 LLM/TTS）
        clear     -> 同 interrupt，并清空上下文（由 session 回调处理）
        其余类型在 serializer 已被过滤。
    """

    def __init__(
        self,
        *,
        on_clear: Any = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._on_clear = on_clear  # async callable(self)，用于清空 LLM 上下文

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            await self._emit_level(frame)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputTransportMessageFrame):
            message = frame.message
            if not isinstance(message, dict):
                return
            msg_type = message.get("type")
            if msg_type == "text":
                text = str(message.get("text", "")).strip()
                if text:
                    await self.push_frame(
                        OutputTransportMessageFrame(
                            message={
                                "type": "transcript",
                                "role": "user",
                                "text": text,
                                "latency_ms": 0,
                            }
                        )
                    )
                    await self.push_frame(
                        TranscriptionFrame(
                            text=text, user_id="", timestamp=_now_iso(), finalized=True
                        )
                    )
                return
            if msg_type == "interrupt":
                await self.push_frame(InterruptionFrame())
                return
            if msg_type == "clear":
                await self.push_frame(InterruptionFrame())
                if self._on_clear is not None:
                    try:
                        await self._on_clear(self)
                    except Exception as exc:
                        logger.warning(f"clear handler failed: {exc}")
                return
            # playback_start / playback_end：透传给输出侧状态机。
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    async def _emit_level(self, frame: InputAudioRawFrame) -> None:
        try:
            samples = np.frombuffer(frame.audio, dtype="<i2").astype(np.float32) / 32768.0
            if samples.size == 0:
                return
            rms = float(np.sqrt(np.mean(np.square(samples))))
            value = min(rms * _LEVEL_GAIN, 1.0)
        except Exception:
            return
        await self.push_frame(
            OutputTransportMessageFrame(message={"type": "level", "value": round(value, 4)})
        )
