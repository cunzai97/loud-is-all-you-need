from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Awaitable, Callable

import httpx
import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from .frames import UserTurnCompleteFrame


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()

# 与旧版一致：去掉标点空白后只剩这些字，视为填充词。
_FILLER_ONLY = re.compile(r"^[嗯恩啊阿呃额唔哼哈呵哦噢嗨唉哎\s，。！？、,.!?~～…·]*$")

PCM16_MAX_SECONDS = 60  # ASR worker 单次上限
_PREROLL_BYTES = int(16000 * 2 * 0.4)  # 400ms 预卷，避免 VAD 起跳时切掉句首


def _pcm16_to_float32_bytes(pcm16: bytes) -> bytes:
    """PCM16 little-endian -> float32 little-endian（ASR worker 的入参格式）。"""
    trimmed = pcm16[: len(pcm16) // 2 * 2]
    samples = np.frombuffer(trimmed, dtype="<i2").astype(np.float32) / 32768.0
    return samples.tobytes()


class HttpAsrProcessor(FrameProcessor):
    """请求/响应式 ASR：用户停说后把整段语音 POST 给 ASR worker。

    每个 VAD 语音段停说时切出一段缓冲，后台 POST float32 PCM 到
    {asr_url}/transcribe；返回后（非填充词时）发 transcript 消息 +
    TranscriptionFrame（最后一段带 finalized=True），并发 UserTurnCompleteFrame
    （只在空/填充词/失败时，用于在无文本的情况下结束轮次）。

    停顿续说：上一段 ASR 还在往返时用户又开口，轮次保持打开，多段转写
    依次并入同一轮次（聚合器拼接）。打断/新轮次：轮次 id 递增，过期结果丢弃。

    填充词/空结果只发 UserTurnCompleteFrame（dropped=True），聚合为空，
    聚合器不会触发 LLM。ASR 卡住时由聚合器 user_turn_stop_timeout 兜底。

    模型没加载时 worker 会回 503：这里在用户开口的瞬间后台预热（warm），
    真撞上 503 时再强制加载并重试一次，见 bot/worker_load.py。
    """

    def __init__(
        self,
        *,
        asr_url: str,
        timeout: float = 30.0,
        warm: Callable[..., Awaitable[bool]] | None = None,
        on_speech_start: Callable[[], Awaitable[Any]] | None = None,
        context_provider: Callable[[], str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._asr_url = asr_url.rstrip("/")
        self._timeout = timeout
        self._warm = warm
        self._on_speech_start = on_speech_start
        # 上下文偏置：每次转写前取最近对话，随 X-ASR-Context 发给 worker。
        self._context_provider = context_provider
        self._buffer = bytearray()
        self._buffer_cap = PCM16_MAX_SECONDS * 16000 * 2
        self._turn_id = 0
        self._inflight: dict[int, int] = {}  # turn_id -> 还在 ASR 往返中的段数
        self._client: httpx.AsyncClient | None = None
        self._tasks: set[asyncio.Task] = set()

    async def setup(self, setup: Any) -> None:
        await super().setup(setup)
        self._client = httpx.AsyncClient()

    async def cleanup(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        await super().cleanup()

    def _reset_buffer(self) -> None:
        self._buffer = bytearray()

    def _trim_buffer(self, keep_bytes: int) -> None:
        """丢弃旧音频，只保留最后 keep_bytes 字节（预卷）。"""
        if len(self._buffer) > keep_bytes:
            del self._buffer[: len(self._buffer) - keep_bytes]

    def _is_filler(self, text: str, audio: bytes) -> bool:
        """复制旧版语义：只有“短促”的填充词才丢弃。

        旧版用 EnergyVAD 的 voiced_ms/voiced_ratio/snr 作为低证据判据，这里
        近似为语音段时长 < 0.55s（拖长的“嗯——”仍然作为正常输入送进 LLM）。
        """
        compact = re.sub(r"[\s，。！？、,.!?~～…·]+", "", text)
        if not _FILLER_ONLY.fullmatch(text) or len(compact) > 2:
            return False
        duration_s = len(audio) / 2 / 16000
        return duration_s < 0.55

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            if len(self._buffer) + len(frame.audio) > self._buffer_cap:
                # 超过 60s 上限：保留尾部（更接近当前语句），丢弃更早的。
                overflow = len(self._buffer) + len(frame.audio) - self._buffer_cap
                del self._buffer[:overflow]
            self._buffer.extend(frame.audio)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._spawn_warm()
            if self._inflight.get(self._turn_id, 0) == 0:
                # 新轮次开始（含打断重说）：丢掉上一轮残留，但保留一段预卷，
                # VAD 要积累 start_secs 才会起跳，否则会切掉句首。
                self._turn_id += 1
                self._trim_buffer(_PREROLL_BYTES)
            else:
                # 停顿后继续说（本轮还有 ASR 往返在进行）：保持轮次。
                logger.debug("user resumed after pause, keeping turn open")
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            await self.push_frame(frame, direction)
            if not self._buffer:
                return
            audio = bytes(self._buffer)
            self._reset_buffer()
            # 旧协议：停说后进入“转写中”状态。
            await self._send_json({"type": "state", "value": "transcribing"})
            self._inflight[self._turn_id] = self._inflight.get(self._turn_id, 0) + 1
            task = asyncio.create_task(self._flush(self._turn_id, audio))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return

        if isinstance(frame, InterruptionFrame):
            # 打断：丢掉旧音频（已切出的段由轮次 id 守卫丢弃），保留预卷。
            self._trim_buffer(_PREROLL_BYTES)
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)

    def _spawn_warm(self) -> None:
        """用户一开口就后台预热，让模型加载和说话同时进行。"""
        if self._on_speech_start is None:
            return
        task = asyncio.create_task(self._on_speech_start())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _transcribe(self, audio: bytes) -> httpx.Response:
        if self._client is None:
            raise RuntimeError("ASR client not ready")
        headers: dict[str, str] = {}
        if self._context_provider is not None:
            try:
                ctx = (self._context_provider() or "").strip()
            except Exception:
                ctx = ""
            if ctx:
                # HTTP header 必须 ASCII：URL-encode，worker 侧 unquote。
                from urllib.parse import quote

                headers["X-ASR-Context"] = quote(ctx[:400])
        return await self._client.post(
            f"{self._asr_url}/transcribe",
            content=_pcm16_to_float32_bytes(audio),
            headers=headers or None,
            timeout=self._timeout,
        )

    async def _flush(self, turn_id: int, audio: bytes) -> None:
        started = time.perf_counter()
        try:
            response = await self._transcribe(audio)
            if response.status_code == 503 and self._warm is not None:
                # worker 在、模型没加载（刚重启或闲置被卸载）：加载后重试一次。
                logger.info("ASR worker 未加载（503），加载后重试")
                await self._warm(force=True)
                response = await self._transcribe(audio)
            response.raise_for_status()
            text = str(response.json().get("text", "")).strip()
        except Exception as exc:
            logger.warning(f"ASR request failed: {exc}")
            is_last = self._release_inflight(turn_id)
            if turn_id == self._turn_id and is_last:
                await self._send_json(
                    {"type": "error", "message": f"语音识别失败：{type(exc).__name__}: {exc}"}
                )
                await self.push_frame(
                    UserTurnCompleteFrame(text=None, dropped=True, latency_ms=None)
                )
            return

        # 轮次已被新轮次取代（打断/重说）：丢弃过期结果。
        if turn_id != self._turn_id:
            logger.debug("ASR result for superseded turn, dropping")
            return

        # 本段是本轮最后一段在途 ASR 时，才发轮次完成标记，
        # 保证多段转写全部并入后才结束轮次。
        is_last = self._release_inflight(turn_id)

        latency_ms = int(round((time.perf_counter() - started) * 1000))
        if not text:
            if is_last:
                await self._send_json({"type": "state", "value": "idle"})
                await self.push_frame(
                    UserTurnCompleteFrame(text=None, dropped=True, latency_ms=latency_ms)
                )
            return

        if self._is_filler(text, audio):
            logger.debug(f"dropping filler-only transcript: {text!r}")
            if is_last:
                await self._send_json({"type": "state", "value": "idle"})
                await self.push_frame(
                    UserTurnCompleteFrame(text=text, dropped=True, latency_ms=latency_ms)
                )
            return

        await self._send_json(
            {"type": "transcript", "role": "user", "text": text, "latency_ms": latency_ms}
        )
        # 最后一段用 finalized=True 结束轮次（在同一条帧里先入聚合再结束，
        # 不会像单独的结束帧那样被打断引发的队列重置丢掉）。
        await self.push_frame(
            TranscriptionFrame(
                text=text, user_id="", timestamp=_now_iso(), finalized=is_last
            )
        )

    def _release_inflight(self, turn_id: int) -> bool:
        count = self._inflight.get(turn_id, 0)
        if count > 1:
            self._inflight[turn_id] = count - 1
            return False
        self._inflight.pop(turn_id, None)
        return True

    async def _send_json(self, message: dict) -> None:
        await self.push_frame(OutputTransportMessageFrame(message=message))
