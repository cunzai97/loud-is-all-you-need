"""开发用假 worker：不占显存，用于在没有空闲 GPU 时验证流水线。

    .venv-pipecat/bin/python -m bot.dev_stub

- 8771 假 ASR：POST /transcribe（raw float32 PCM）-> {"text": <固定文本>}
- 8772 假 TTS：POST /synthesize -> 按文本长度生成一段正弦波 WAV
- 两个端口都有 GET /health

环境变量：ASR_STUB_PORT / TTS_STUB_PORT / ASR_STUB_TEXT / ASR_STUB_DELAY_MS
"""

from __future__ import annotations

import asyncio
import io
import math
import os
import struct
import wave

from fastapi import FastAPI, Request
from fastapi.responses import Response
from loguru import logger

ASR_PORT = int(os.getenv("ASR_STUB_PORT", "8771"))
TTS_PORT = int(os.getenv("TTS_STUB_PORT", "8772"))
ASR_TEXT = os.getenv("ASR_STUB_TEXT", "你好，帮我看看今天的天气怎么样")
ASR_DELAY_MS = int(os.getenv("ASR_STUB_DELAY_MS", "300"))
TTS_SAMPLE_RATE = 22050

asr_app = FastAPI()
tts_app = FastAPI()


@asr_app.get("/health")
async def asr_health() -> dict:
    return {"ok": True, "loaded": True, "model": "stub-asr"}


@asr_app.post("/transcribe")
async def transcribe(request: Request) -> dict:
    body = await request.body()
    samples = len(body) // 4
    if ASR_DELAY_MS:
        await asyncio.sleep(ASR_DELAY_MS / 1000)
    text = ASR_TEXT if samples > 4000 else ""
    logger.info(f"stub ASR: {samples} samples ({samples / 16000:.2f}s) -> {text!r}")
    return {"text": text}


def _tone_wav(text: str) -> bytes:
    duration = max(0.6, min(6.0, len(text) * 0.18))
    frames = int(TTS_SAMPLE_RATE * duration)
    freq = 220.0 + 20.0 * (len(text) % 8)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_SAMPLE_RATE)
        data = bytearray()
        for i in range(frames):
            # 带淡入淡出的正弦波，避免爆音
            env = min(1.0, i / 800.0, (frames - i) / 800.0)
            value = int(6000 * env * math.sin(2 * math.pi * freq * i / TTS_SAMPLE_RATE))
            data += struct.pack("<h", value)
        w.writeframes(bytes(data))
    return buf.getvalue()


@tts_app.get("/health")
async def tts_health() -> dict:
    return {"ok": True, "loaded": True, "model_dir": "stub-tts"}


@tts_app.post("/synthesize")
async def synthesize(request: Request) -> Response:
    payload = await request.json()
    text = str(payload.get("text", ""))
    wav = _tone_wav(text)
    logger.info(f"stub TTS: {text!r} -> {len(wav)} bytes")
    return Response(content=wav, media_type="audio/wav")


async def _serve(app: FastAPI, port: int) -> None:
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    await uvicorn.Server(config).serve()


async def main() -> None:
    logger.info(f"stub workers: asr=127.0.0.1:{ASR_PORT} tts=127.0.0.1:{TTS_PORT}")
    await asyncio.gather(_serve(asr_app, ASR_PORT), _serve(tts_app, TTS_PORT))


if __name__ == "__main__":
    asyncio.run(main())
