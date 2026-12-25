from __future__ import annotations

import asyncio
import base64
import io
import time
import wave
from typing import Any

from pipecat.frames.frames import (
    AggregatedTextFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .frames import EmotionTextFrame
from .spoken_tracker import SpokenTracker

# 旧协议状态机：idle / listening / transcribing / thinking / speaking
_IDLE = "idle"
_LISTENING = "listening"
_SPEAKING = "speaking"


def _pcm16_to_wav(pcm16: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)
    return buf.getvalue()


class LegacyOutputProcessor(FrameProcessor):
    """输出侧旧协议桥接：把 pipecat 帧翻译成前端 JSON 消息。

    - 状态机：UserStartedSpeakingFrame -> listening；首个音频 -> speaking；
      客户端 playback_end / 响应结束后 -> idle。transcribing 由 STT processor 发，
      thinking / assistant_delta / assistant_done 由 LegacyTextProcessor 发。
    - 音频按句缓冲：TTSStartedFrame 开句，TTSStoppedFrame 收尾，
      合成一条 {"type":"audio","data":b64wav,"text","latency_ms"}。
    - InterruptionFrame -> 丢弃缓冲 + stop_audio。
    """

    def __init__(self, *, spoken_tracker: SpokenTracker | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self._spoken_tracker = spoken_tracker
        self._state = _IDLE
        self._sample_rate = 24000
        # 句子缓冲
        self._audio_buf = bytearray()
        self._sentence_text: str | None = None
        self._sentence_emotion = ""
        self._sentence_started_at: float | None = None
        self._first_audio_at: float | None = None
        # LLM 时延
        self._response_ended = False
        self._idle_task: asyncio.Task | None = None

    async def setup(self, setup: Any) -> None:
        await super().setup(setup)
        self._sample_rate = getattr(setup, "audio_out_sample_rate", 24000) or 24000

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            self._cancel_idle_task()
            await self._set_state(_LISTENING)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            self._cancel_idle_task()
            await self._flush_audio(discard=True)
            await self._send({"type": "stop_audio"})
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self._response_ended = False
            self._spoken_tracker.reset() if self._spoken_tracker else None
            self._cancel_idle_task()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            self._response_ended = True
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSStartedFrame):
            # 新句子开始（基类在 run_tts 前推送）。
            if self._audio_buf:
                await self._flush_audio()
            self._audio_buf = bytearray()
            self._sentence_text = None
            self._sentence_started_at = time.perf_counter()
            self._first_audio_at = None
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, OutputAudioRawFrame):
            self._audio_buf.extend(frame.audio)
            if self._first_audio_at is None and self._sentence_started_at is not None:
                self._first_audio_at = time.perf_counter()
                await self._set_state(_SPEAKING)
            # 音频由本 processor 转成 audio 消息，不再下传。
            return

        if isinstance(frame, AggregatedTextFrame):
            # 基类在合成完成后推送句子文本（TTSTextFrame 是其子类）；
            # 带情绪的句子（EmotionTextFrame）还会多给一个情绪描述。
            if isinstance(frame, EmotionTextFrame):
                self._sentence_emotion = frame.emotion
            if frame.text:
                self._sentence_text = frame.text
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSStoppedFrame):
            await self._flush_audio()
            if self._response_ended and self._state == _SPEAKING:
                # 最后一句也播完了：打断模式下前端不会发 playback_end，
                # 延迟一小段（客户端本地播放收尾）后回到 idle。
                self._schedule_idle(1.0)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InputTransportMessageFrame):
            message = frame.message
            if isinstance(message, dict) and message.get("type") == "playback_end":
                self._cancel_idle_task()
                if self._state == _SPEAKING:
                    await self._set_state(_IDLE)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, ErrorFrame):
            error = getattr(frame, "error", None)
            await self._send(
                {"type": "error", "message": f"{type(error).__name__}: {error}" if error else "unknown error"}
            )
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, EndFrame):
            await self._flush_audio(discard=True)

        await self.push_frame(frame, direction)

    async def _flush_audio(self, discard: bool = False) -> None:
        if not self._audio_buf:
            return
        audio = bytes(self._audio_buf)
        self._audio_buf = bytearray()
        if discard:
            return
        latency_ms = 0
        if self._first_audio_at is not None and self._sentence_started_at is not None:
            latency_ms = int(round((self._first_audio_at - self._sentence_started_at) * 1000))
        wav = _pcm16_to_wav(audio, self._sample_rate)
        sentence_text = self._sentence_text or ""
        message = {
            "type": "audio",
            "data": base64.b64encode(wav).decode("ascii"),
            "text": sentence_text,
            "latency_ms": latency_ms,
        }
        if self._sentence_emotion:
            message["emotion"] = self._sentence_emotion
        self._sentence_emotion = ""
        # 这句的音频完整送出去了 → 算“已念出”（barge-in 截断的事实来源）。
        if self._spoken_tracker is not None:
            self._spoken_tracker.add(sentence_text)
        await self._send(message)

    async def _set_state(self, value: str) -> None:
        if value == self._state:
            return
        self._state = value
        await self._send({"type": "state", "value": value})

    def _schedule_idle(self, delay: float) -> None:
        self._cancel_idle_task()
        self._idle_task = asyncio.create_task(self._go_idle_after(delay))

    def _cancel_idle_task(self) -> None:
        if self._idle_task is not None and not self._idle_task.done():
            self._idle_task.cancel()
        self._idle_task = None

    async def _go_idle_after(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
            if self._state == _SPEAKING:
                await self._set_state(_IDLE)
        except asyncio.CancelledError:
            pass

    async def _send(self, message: dict) -> None:
        await self.push_frame(OutputTransportMessageFrame(message=message))
