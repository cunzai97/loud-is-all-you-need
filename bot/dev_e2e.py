"""开发用端到端驱动：连 /ws，喂真实语音（音色参考音频）+ 打字，打印旧协议消息。

    .venv-pipecat/bin/python -m bot.dev_e2e --url ws://127.0.0.1:8769/ws

会依次跑：
1) 语音轮次：发参考音频前 2.5s -> 1.5s 静音（触发 VAD 起停 + ASR + LLM + TTS）
2) 打字轮次：{"type":"text", ...}
3) 打字后立刻 {"type":"interrupt"}，验证 stop_audio / 打断

只做观测，不修改任何东西；音频来自本机参考音频。
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path

import numpy as np
from loguru import logger

from .session import voice_reference_path

TARGET_RATE = 16000
CHUNK_SAMPLES = 1024  # 64ms


def load_pcm16(path: Path, seconds: float) -> bytes:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        frames = w.readframes(int(rate * seconds))
    if width != 2:
        raise ValueError(f"unsupported sample width: {width}")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != TARGET_RATE:
        count = int(len(samples) * TARGET_RATE / rate)
        idx = np.linspace(0, len(samples) - 1, count)
        samples = np.interp(idx, np.arange(len(samples)), samples)
    return samples.astype("<i2").tobytes()


def chunks(pcm: bytes, size: int):
    step = size * 2
    for offset in range(0, len(pcm), step):
        yield pcm[offset : offset + step]


async def send_audio(ws, pcm: bytes, *, realtime: bool = True) -> None:
    for chunk in chunks(pcm, CHUNK_SAMPLES):
        await ws.send(chunk)
        if realtime:
            await asyncio.sleep(CHUNK_SAMPLES / TARGET_RATE)


def wav_info(data: bytes) -> tuple[int, float]:
    """检查 audio 消息里的 WAV 头：采样率与时长。"""
    if not data.startswith(b"RIFF"):
        return 0, 0.0
    rate = int.from_bytes(data[24:28], "little")
    channels = int.from_bytes(data[22:24], "little") or 1
    bits = int.from_bytes(data[34:36], "little") or 16
    payload = max(0, len(data) - 44)
    secs = payload / (rate * channels * bits // 8) if rate else 0.0
    return rate, secs


def short(value: object, limit: int = 120) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


async def pump(ws, stop: asyncio.Event) -> None:
    while not stop.is_set():
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
        except asyncio.TimeoutError:
            continue
        except Exception as exc:
            logger.info(f"<- connection closed: {type(exc).__name__}: {exc}")
            stop.set()
            return
        try:
            message = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            logger.info(f"<- (non-json) {short(raw)}")
            continue
        kind = message.get("type")
        if kind == "level":
            continue
        if kind == "audio":
            data = base64.b64decode(message.get("data", ""))
            rate, secs = wav_info(data)
            logger.info(
                f"<- audio wav={len(data)}B rate={rate} dur={secs:.2f}s "
                f"text={short(message.get('text'))!r} latency_ms={message.get('latency_ms')}"
            )
            continue
        logger.info(f"<- {json.dumps(message, ensure_ascii=False)[:300]}")


async def run(url: str, reference: Path, speech_seconds: float) -> None:
    import websockets

    pcm = load_pcm16(reference, speech_seconds)
    silence = b"\x00\x00" * int(TARGET_RATE * 1.5)
    logger.info(f"reference={reference} speech={len(pcm) / 2 / TARGET_RATE:.2f}s")

    async with websockets.connect(url, max_size=None) as ws:
        stop = asyncio.Event()
        pump_task = asyncio.create_task(pump(ws, stop))
        await asyncio.sleep(0.5)

        logger.info("=== 1) 语音轮次 ===")
        await send_audio(ws, pcm)
        await send_audio(ws, silence)
        await asyncio.sleep(30)

        logger.info("=== 2) 打字轮次 ===")
        await ws.send(json.dumps({"type": "text", "text": "用一句话介绍你自己"}))
        await asyncio.sleep(25)

        logger.info("=== 3) 打字 + 立刻打断 ===")
        await ws.send(json.dumps({"type": "text", "text": "从一数到一百"}))
        await asyncio.sleep(1.0)
        await ws.send(json.dumps({"type": "interrupt"}))
        await asyncio.sleep(5)

        logger.info("=== 4) 打断后再说一句 ===")
        await ws.send(json.dumps({"type": "text", "text": "我们刚才聊了什么"}))
        await asyncio.sleep(25)

        logger.info("=== 5) clear 清空上下文 ===")
        await ws.send(json.dumps({"type": "clear"}))
        await asyncio.sleep(1)
        await ws.send(json.dumps({"type": "text", "text": "你好"}))
        await asyncio.sleep(20)

        stop.set()
        pump_task.cancel()
        await asyncio.gather(pump_task, return_exceptions=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8769/ws")
    parser.add_argument("--reference", default=str(voice_reference_path()))
    parser.add_argument("--seconds", type=float, default=2.5)
    args = parser.parse_args()
    asyncio.run(run(args.url, Path(args.reference), args.seconds))


if __name__ == "__main__":
    main()
