from __future__ import annotations

import time
from typing import Any

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class LegacyTextProcessor(FrameProcessor):
    """LLM 文本流转成旧协议消息。

    放在 LLM 与 TTS 之间：TTS 服务内部会消费 TextFrame（聚合成句子再合成），
    所以下游的输出处理器看不到文本增量，assistant_delta / assistant_done
    只能在这里发。

    - LLMFullResponseStartFrame -> state=thinking（并开始计时）
    - LLMTextFrame              -> {"type":"assistant_delta","text"}
    - LLMFullResponseEndFrame   -> {"type":"assistant_done","latency_ms"}（首字时延）

    所有帧原样下传，不影响 TTS。
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._started_at: float | None = None
        self._first_token_at: float | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._started_at = time.perf_counter()
            self._first_token_at = None
            await self._send({"type": "state", "value": "thinking"})
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame):
            if self._first_token_at is None:
                self._first_token_at = time.perf_counter()
            await self._send({"type": "assistant_delta", "text": frame.text})
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            latency_ms = 0
            if self._started_at is not None and self._first_token_at is not None:
                latency_ms = int(round((self._first_token_at - self._started_at) * 1000))
            await self._send({"type": "assistant_done", "latency_ms": latency_ms})
            self._started_at = None
            self._first_token_at = None
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    async def _send(self, message: dict) -> None:
        await self.push_frame(OutputTransportMessageFrame(message=message))
