from __future__ import annotations

import json
from typing import Any

from loguru import logger

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    OutputTransportMessageFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

# 旧协议中需要进入流水线的 JSON 控制消息类型；其余忽略。
_CONTROL_TYPES = {"text", "interrupt", "clear", "playback_start", "playback_end"}

AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1


class LegacyFrameSerializer(FrameSerializer):
    """旧前端 WebSocket 协议 <-> pipecat 帧。

    入站：
      - 二进制 PCM16 16kHz 单声道 -> InputAudioRawFrame
      - JSON 控制消息（text/interrupt/clear/playback_start/playback_end）
        -> InputTransportMessageFrame
      - 其它 JSON -> 忽略（返回 None）

    出站：
      - OutputTransportMessageFrame -> JSON 文本（state/level/transcript/audio/...）
      - 其余帧 -> 忽略（音频由 LegacyOutputProcessor 转成消息帧）
    """

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, (bytes, bytearray)):
            if len(data) < 2:
                return None
            return InputAudioRawFrame(
                audio=bytes(data),
                sample_rate=AUDIO_SAMPLE_RATE,
                num_channels=AUDIO_CHANNELS,
            )

        try:
            message = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            logger.debug(f"legacy serializer: ignoring non-JSON text: {data[:80]!r}")
            return None

        if not isinstance(message, dict):
            return None

        if message.get("type") not in _CONTROL_TYPES:
            return None
        return InputTransportMessageFrame(message=message)

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputTransportMessageFrame):
            return json.dumps(frame.message, ensure_ascii=False)
        if isinstance(frame, (EndFrame, CancelFrame)):
            return None
        return None

    async def setup(self, setup: Any) -> None:
        return None
