"""Pipecat 版语音会话服务（与旧 app.main 并存，开发期跑在 8769）。

- `/ws`：旧协议 WebSocket 语音会话（前端 static/app.js 基本不用改）。
- `/api/health`：worker 就绪状态，供探活/排查。

模型 worker（ASR 8766 / IndexTTS 8767 / CosyVoice3 8768）保持独立进程，
本进程只做编排，不需要 torch。
"""

from __future__ import annotations

import os

from fastapi import FastAPI, WebSocket
from loguru import logger

from .session import (
    load_config,
    probe_workers,
    serve_voice_socket,
    voice_reference_path,
)

DEFAULT_HOST = os.getenv("BOT_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("BOT_PORT", "8769"))

app = FastAPI(title="local-voice-ai pipecat bot")


@app.get("/api/health")
async def health() -> dict:
    try:
        config = load_config()
    except Exception as exc:
        return {"ok": False, "engine": "pipecat", "load_error": f"{type(exc).__name__}: {exc}"}
    ready, asr_loaded, load_error = await probe_workers(config)
    return {
        "ok": ready,
        "engine": "pipecat",
        "speech": ready,
        "asr_loaded": asr_loaded,
        "voice_reference_ready": voice_reference_path().is_file(),
        "tts_engine": config["models"].get("tts_engine"),
        "allow_barge_in": bool(config["models"].get("allow_barge_in", False)),
        "load_error": load_error,
    }


@app.websocket("/ws")
async def voice_socket(websocket: WebSocket) -> None:
    await serve_voice_socket(websocket)


def main() -> None:
    import uvicorn

    logger.info(f"pipecat bot listening on http://{DEFAULT_HOST}:{DEFAULT_PORT}")
    uvicorn.run(app, host=DEFAULT_HOST, port=DEFAULT_PORT, log_level="info")


if __name__ == "__main__":
    main()
