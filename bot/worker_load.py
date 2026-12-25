"""按需拉起 HTTP worker 的模型（Pipecat 路径的懒加载）。

旧主进程 app.main 里有 ensure_asr_loaded / ensure_tts_loaded：worker 服务在、
但模型还没加载时先 /load 再干活（ASR 闲置 30 分钟还会自动 unload 省显存）。
但 /ws 走 Pipecat 流水线时并不经过那层，于是“刚重启服务”或“ASR 被闲置卸载”
之后的第一句会直接撞 503，页面上就是

    语音识别失败：HTTPStatusError: Server error '503 Service Unavailable'

这里补上同一套语义：先读 worker 的 /health，loaded=false 就 POST /load
（模型路径从 health 里取，worker 自己知道该加载哪个），Warmer 保证同一个
worker 不会被并发重复加载。

调用时机（见 bot/session.py）：用户一开口就后台预热，让加载和说话并行；
真的撞上 503 时再强制重试一次，兜住预热没赶上的情况。
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

import httpx
from loguru import logger

HEALTH_TIMEOUT = 10.0
LOAD_TIMEOUT = 900.0

Loader = Callable[[], Awaitable[bool]]
WarmCallable = Callable[..., Awaitable[bool]]


class Warmer:
    """同一个 worker 只自动加载一次，并发调用共享同一次加载。"""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._loaded: set[str] = set()

    async def warm(
        self, key: str, loader: Loader, *, force: bool = False
    ) -> bool:
        if key in self._loaded and not force:
            return True
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key in self._loaded and not force:
                return True
            ok = await loader()
            if ok:
                self._loaded.add(key)
            return ok


async def _load(base_url: str, build_payload: Any, label: str) -> bool:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        logger.warning(f"{label}: 未配置服务地址，跳过自动加载")
        return False
    try:
        async with httpx.AsyncClient() as client:
            health = await client.get(f"{base}/health", timeout=HEALTH_TIMEOUT)
            health.raise_for_status()
            status = health.json()
            if status.get("loaded"):
                return True
            payload = build_payload(status)
            if payload is None:
                logger.warning(f"{label}: health 里没有模型路径，跳过自动加载")
                return False
            logger.info(f"{label}: 模型未加载，自动 /load（首次可能要十几秒）")
            response = await client.post(f"{base}/load", json=payload, timeout=LOAD_TIMEOUT)
            response.raise_for_status()
            logger.info(f"{label}: 模型已加载")
            return bool(response.json().get("loaded", True))
    except Exception as exc:
        logger.warning(f"{label}: 自动加载失败 {type(exc).__name__}: {exc}")
        return False


def asr_loader(base_url: str, *, device: str = "cuda") -> Loader:
    """ASR worker（/load 需要 model_path）——路径取自它自己的 health。"""

    def payload(status: dict[str, Any]) -> dict[str, Any] | None:
        model = str(status.get("model") or "").strip()
        return {"model_path": model, "device": device} if model else None

    return lambda: _load(base_url, payload, "ASR worker")


def tts_loader(
    base_url: str,
    *,
    engine: str,
    reference_audio: str = "",
    device: str = "cuda",
) -> Loader:
    """TTS worker（/load 需要 model_dir；IndexTTS 还要参考音频）。"""

    def payload(status: dict[str, Any]) -> dict[str, Any] | None:
        model_dir = str(status.get("model_dir") or "").strip()
        if not model_dir:
            return None
        body: dict[str, Any] = {"model_dir": model_dir, "device": device}
        if engine == "indextts2_5" and reference_audio:
            body["reference_audio"] = reference_audio
        return body

    return lambda: _load(base_url, payload, f"{engine} worker")
