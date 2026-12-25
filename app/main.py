from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config_store import ConfigStore
from .llm import LLMClient
from .memory import MemoryStore
from .model_manager import ModelManager
from .settings import settings
from .speech import (
    ASRService,
    CosyVoiceTTSService,
    EnergyVAD,
    IndexTTSService,
    SentenceBuffer,
    TTSService,
    decode_reference_audio,
    load_clone_metadata,
    pcm16_to_float32,
    save_clone_reference,
)


config_store = ConfigStore()
runtime_config = config_store.get()
memory = MemoryStore(config_store.directory / "memory.sqlite3")
model_manager = ModelManager()
speech_device = runtime_config["models"].get("speech_device", "cuda")
model_root = Path(runtime_config["models"]["directory"]).expanduser()


def installed_or_configured(root: Path, directory_name: str, configured: str) -> str:
    candidate = root / directory_name
    return str(candidate if candidate.exists() else Path(configured).expanduser())


asr = ASRService(
    installed_or_configured(model_root, "Qwen3-ASR-0.6B-hf", settings.asr_model),
    settings.asr_service_url,
    speech_device,
)
qwen_tts = TTSService(
    installed_or_configured(model_root, "Qwen3-TTS-12Hz-1.7B-Base", settings.tts_model),
    "cpu" if speech_device == "cpu" else "cuda:0",
    "float32" if speech_device == "cpu" else "float16",
    settings.tts_ref_audio,
    settings.tts_ref_text,
    settings.tts_x_vector_only,
    settings.voice_data_dir,
)
index_tts = IndexTTSService(
    str(model_root / "IndexTTS-2.5"),
    settings.index_tts_service_url,
    device=speech_device,
    ref_audio=settings.tts_ref_audio,
    instruction=runtime_config["models"].get("tts_instruction", ""),
    voice_data_dir=settings.voice_data_dir,
)
cosy_tts = CosyVoiceTTSService(
    str(model_root / "Fun-CosyVoice3-0.5B-2512"),
    settings.cosy_tts_service_url,
    device=speech_device,
    ref_audio=settings.tts_ref_audio,
    instruction=runtime_config["models"].get("tts_instruction", ""),
    voice_data_dir=settings.voice_data_dir,
)
llm = LLMClient(
    runtime_config["llm"].get("base_url") or settings.llm_url,
    runtime_config["llm"].get("api_key", ""),
    runtime_config["llm"].get("model", ""),
    runtime_config["llm"].get("system_prompt", ""),
)
gpu_lock = asyncio.Lock()
models_ready = asyncio.Event()
load_error: str | None = None
asr_load_error: str | None = None
asr_last_activity: float | None = None
asr_idle_task: asyncio.Task | None = None


def active_tts():
    engine = config_store.get()["models"].get("tts_engine", "qwen3")
    if engine == "indextts2_5":
        return index_tts
    if engine == "cosyvoice3":
        return cosy_tts
    return qwen_tts


def active_tts_info() -> tuple[str, str]:
    engine = config_store.get()["models"].get("tts_engine", "qwen3")
    if engine == "indextts2_5":
        return engine, "IndexTTS-2.5"
    if engine == "cosyvoice3":
        return engine, "Fun-CosyVoice3-0.5B-2512"
    return "qwen3", "Qwen3-TTS-12Hz-1.7B-Base"


async def run_gpu_call(function, *args):
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await task
        raise


async def load_models() -> None:
    # Speech models are intentionally lazy so the idle service owns no CUDA
    # context or VRAM. ASR/TTS load on their first actual use.
    models_ready.set()


@asynccontextmanager
async def lifespan(_: FastAPI):
    task = asyncio.create_task(load_models())
    yield
    task.cancel()
    cancel_asr_idle_timer()
    with contextlib.suppress(asyncio.CancelledError):
        await task


app = FastAPI(title="Local Voice AI", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")


class ASRTranscriptionRequest(BaseModel):
    audio: str
    sample_rate: int = 16000
    language: str = "Chinese"


class AppSettingsRequest(BaseModel):
    llm: dict | None = None
    models: dict | None = None
    memory: dict | None = None


class ModelDownloadRequest(BaseModel):
    model_id: str


class TTSSynthesisRequest(BaseModel):
    text: str


def cancel_asr_idle_timer() -> None:
    global asr_idle_task
    if asr_idle_task and not asr_idle_task.done():
        asr_idle_task.cancel()
    asr_idle_task = None


async def unload_asr_after_idle(activity_mark: float) -> None:
    try:
        await asyncio.sleep(settings.asr_idle_timeout_seconds)
        if asr_last_activity != activity_mark:
            return
        async with gpu_lock:
            if asr_last_activity == activity_mark:
                await run_gpu_call(asr.unload)
    except asyncio.CancelledError:
        return


def touch_asr_activity() -> None:
    global asr_last_activity, asr_idle_task
    asr_last_activity = time.monotonic()
    cancel_asr_idle_timer()
    asr_idle_task = asyncio.create_task(unload_asr_after_idle(asr_last_activity))


async def ensure_asr_loaded() -> None:
    global asr_load_error
    if asr.loaded and await asyncio.to_thread(asr.available) and asr.loaded:
        touch_asr_activity()
        return
    try:
        async with gpu_lock:
            if not asr.loaded:
                await run_gpu_call(asr.load)
        asr_load_error = None
        touch_asr_activity()
    except Exception as exc:
        asr_load_error = f"{type(exc).__name__}: {exc}"
        raise


async def ensure_tts_loaded() -> None:
    global load_error
    tts = active_tts()
    if tts.loaded and await asyncio.to_thread(tts.available) and tts.loaded:
        return
    try:
        if not tts.reference_ready:
            if tts.model_available:
                raise RuntimeError("TTS 模型已安装，但缺少参考音频；请先在页面右侧导入 3–30 秒录音")
            raise RuntimeError("TTS 模型未安装；请先在设置中下载模型")
        async with gpu_lock:
            if not tts.loaded:
                await run_gpu_call(tts.load)
        load_error = None
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"
        raise


async def recycle_process_after_response() -> None:
    # A fresh process is the only reliable way to destroy CUDA's per-process
    # context. systemd restarts this service into a zero-VRAM idle state.
    await asyncio.sleep(0.35)
    os._exit(0)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")


@app.get("/api/health")
async def health() -> dict:
    tts = active_tts()
    tts_engine, tts_model_name = active_tts_info()
    llm_ready, asr_service_ready, tts_service_ready = await asyncio.gather(
        llm.healthy(),
        asyncio.to_thread(asr.available),
        asyncio.to_thread(tts.available),
    )
    return {
        "ok": models_ready.is_set(),
        "llm": llm_ready,
        "speech": models_ready.is_set(),
        "load_error": load_error,
        "asr_loaded": asr.loaded,
        "asr_service_ready": asr_service_ready,
        "asr_load_error": asr_load_error,
        # Do not call get_device_name here: it initializes a CUDA context just
        # by polling health and defeats the zero-VRAM idle state.
        "cuda": "available" if torch.cuda.is_available() else None,
        "speech_device": config_store.get()["models"].get("speech_device", "cuda"),
        "tts_engine": tts_engine,
        "voice_engine": VOICE_ENGINE if _PIPECAT_SESSION else "legacy",
        "tts_model": tts_model_name,
        "tts_service_ready": tts_service_ready,
        "tts_model_available": tts.model_available,
        "tts_loaded": tts.loaded,
        "voice_reference_ready": tts.reference_ready,
    }


@app.get("/api/settings")
async def get_app_settings() -> dict:
    return config_store.public()


@app.put("/api/settings")
async def update_app_settings(payload: AppSettingsRequest) -> dict:
    global load_error, asr_load_error
    patch = payload.model_dump(exclude_none=True)
    previous = config_store.get()
    old_tts = active_tts()
    if "llm" in patch:
        current = config_store.get()["llm"]
        incoming = patch["llm"]
        if not str(incoming.get("api_key", "")).strip():
            incoming["api_key"] = current.get("api_key", "")
        base_url = str(incoming.get("base_url", current["base_url"])).strip()
        if not base_url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="API 地址必须以 http:// 或 https:// 开头")
        system_prompt = str(incoming.get("system_prompt", current.get("system_prompt", "")))
        if len(system_prompt) > 12000:
            raise HTTPException(status_code=400, detail="系统提示词不能超过 12000 个字符")
    if "models" in patch:
        incoming_models = patch["models"]
        engine = str(incoming_models.get("tts_engine", previous["models"].get("tts_engine", "qwen3")))
        if engine not in {"qwen3", "indextts2_5", "cosyvoice3"}:
            raise HTTPException(status_code=400, detail="未知的 TTS 引擎")
        device = str(incoming_models.get("speech_device", previous["models"].get("speech_device", "cuda")))
        if device not in {"cpu", "cuda"}:
            raise HTTPException(status_code=400, detail="语音设备只能选择 CPU 或 CUDA")
        source = str(incoming_models.get("download_source", previous["models"].get("download_source", "modelscope")))
        if source not in {"modelscope", "huggingface"}:
            raise HTTPException(status_code=400, detail="未知的模型下载源")
        instruction = str(
            incoming_models.get(
                "tts_instruction",
                previous["models"].get("tts_instruction", ""),
            )
        ).strip()
        if len(instruction) > 300:
            raise HTTPException(status_code=400, detail="声音风格指令不能超过 300 个字符")
        incoming_models["tts_instruction"] = instruction
        if "allow_barge_in" in incoming_models and not isinstance(
            incoming_models["allow_barge_in"], bool
        ):
            raise HTTPException(status_code=400, detail="语音打断设置必须为布尔值")
    updated = config_store.update(patch)
    new_tts = active_tts()
    new_model_root = Path(updated["models"]["directory"]).expanduser()
    new_index_path = str(new_model_root / "IndexTTS-2.5")
    new_cosy_path = str(new_model_root / "Fun-CosyVoice3-0.5B-2512")
    runtime_keys = {"directory", "tts_engine", "speech_device"}
    runtime_changed = any(
        previous["models"].get(key) != updated["models"].get(key)
        for key in runtime_keys
    )
    if runtime_changed:
        cancel_asr_idle_timer()
        async with gpu_lock:
            await run_gpu_call(asr.unload)
            await run_gpu_call(old_tts.unload)
            if qwen_tts is not old_tts:
                await run_gpu_call(qwen_tts.unload)
            if index_tts is not old_tts:
                await run_gpu_call(index_tts.unload)
            if cosy_tts is not old_tts:
                await run_gpu_call(cosy_tts.unload)
        load_error = None
        asr_load_error = None
    if runtime_changed:
        new_device = updated["models"].get("speech_device", "cuda")
        asr.set_runtime(
            installed_or_configured(new_model_root, "Qwen3-ASR-0.6B-hf", settings.asr_model),
            new_device,
        )
        qwen_tts.set_runtime(
            installed_or_configured(
                new_model_root,
                "Qwen3-TTS-12Hz-1.7B-Base",
                settings.tts_model,
            ),
            new_device,
            "float32" if new_device == "cpu" else "float16",
        )
        index_tts.set_runtime(new_index_path, new_device)
        cosy_tts.set_runtime(new_cosy_path, new_device)
    index_tts.set_instruction(updated["models"].get("tts_instruction", ""))
    cosy_tts.set_instruction(updated["models"].get("tts_instruction", ""))
    await llm.configure(
        updated["llm"]["base_url"],
        updated["llm"].get("api_key", ""),
        updated["llm"].get("model", ""),
        updated["llm"].get("system_prompt", ""),
    )
    return config_store.public()


@app.post("/api/settings/test-llm")
async def test_llm_connection(payload: AppSettingsRequest | None = None) -> dict:
    started = time.perf_counter()
    current = config_store.get()["llm"]
    incoming = payload.llm if payload and payload.llm else {}
    base_url = str(incoming.get("base_url", current["base_url"])).strip()
    if not base_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="API 地址必须以 http:// 或 https:// 开头")
    api_key = str(incoming.get("api_key", "")).strip() or current.get("api_key", "")
    model = str(incoming.get("model", current.get("model", ""))).strip()
    candidate = LLMClient(base_url, api_key, model)
    try:
        name = await candidate.model_name()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"连接失败：{type(exc).__name__}: {exc}") from exc
    finally:
        await candidate.close()
    return {"ok": True, "model": name, "latency_ms": round((time.perf_counter() - started) * 1000)}


@app.get("/api/memory")
async def memory_status(limit: int = 30) -> dict:
    return {"enabled": bool(config_store.get()["memory"].get("enabled", True)), "count": memory.count(), "items": memory.recent(limit)}


@app.delete("/api/memory")
async def clear_memory() -> dict:
    memory.clear()
    return {"ok": True, "count": 0}


@app.get("/api/models")
async def list_models() -> dict:
    models = config_store.get()["models"]
    return {"directory": models["directory"], "items": model_manager.list(models["directory"])}


@app.post("/api/models/download")
async def download_model(payload: ModelDownloadRequest) -> dict:
    models = config_store.get()["models"]
    if payload.model_id not in {item["id"] for item in model_manager.list(models["directory"])}:
        raise HTTPException(status_code=404, detail="未知模型")
    asyncio.create_task(
        model_manager.download(
            payload.model_id,
            models["directory"],
            source=models.get("download_source", "modelscope"),
            endpoint=models.get("mirror", ""),
        )
    )
    return {"ok": True, "status": "downloading"}


@app.get("/api/tts/status")
async def tts_status() -> dict:
    tts = active_tts()
    engine, model_name = active_tts_info()
    return {
        "engine": engine,
        "device": config_store.get()["models"].get("speech_device", "cuda"),
        "model": model_name,
        "service_ready": await asyncio.to_thread(tts.available),
        "model_available": tts.model_available,
        "reference_ready": tts.reference_ready,
        "loaded": tts.loaded,
        "error": load_error,
    }


@app.post("/api/tts/load")
async def tts_load() -> dict:
    try:
        await ensure_tts_loaded()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"TTS 模型加载失败：{type(exc).__name__}: {exc}",
        ) from exc
    return await tts_status()


@app.post("/api/tts/synthesize")
async def tts_synthesize(payload: TTSSynthesisRequest) -> Response:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="合成文本不能为空")
    if len(text) > 500:
        raise HTTPException(status_code=400, detail="单次测试文本不能超过 500 字符")
    try:
        await ensure_tts_loaded()
        tts = active_tts()
        async with gpu_lock:
            audio = await run_gpu_call(tts.synthesize_sync, text)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"TTS 合成失败：{type(exc).__name__}: {exc}",
        ) from exc
    return Response(content=audio, media_type="audio/wav")


@app.post("/api/tts/unload")
async def tts_unload() -> dict:
    async with gpu_lock:
        await run_gpu_call(active_tts().unload)
    return await tts_status()


@app.get("/api/asr/status")
async def asr_status() -> dict:
    idle_seconds = None
    if asr.loaded and asr_last_activity is not None:
        idle_seconds = max(0, int(time.monotonic() - asr_last_activity))
    return {
        "loaded": asr.loaded,
        "device": config_store.get()["models"].get("speech_device", "cuda"),
        "idle_seconds": idle_seconds,
        "idle_timeout_seconds": settings.asr_idle_timeout_seconds,
        "max_audio_seconds": settings.asr_max_audio_seconds,
        "error": asr_load_error,
    }


@app.post("/api/asr/load")
async def asr_load() -> dict:
    try:
        await ensure_asr_loaded()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"ASR 模型加载失败：{type(exc).__name__}: {exc}",
        ) from exc
    return await asr_status()


@app.post("/api/asr/transcribe")
async def asr_transcribe(payload: ASRTranscriptionRequest) -> dict:
    if payload.sample_rate != 16000:
        raise HTTPException(status_code=400, detail="目前仅支持 16000 Hz 单声道 PCM16 音频")
    try:
        data = base64.b64decode(payload.audio, validate=True)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="音频数据不是有效的 Base64") from exc
    if len(data) % 2:
        raise HTTPException(status_code=400, detail="PCM16 音频字节数无效")
    duration = len(data) / (payload.sample_rate * 2)
    if duration < 0.25:
        raise HTTPException(status_code=400, detail="录音太短，请至少录制 0.25 秒")
    if duration > settings.asr_max_audio_seconds:
        raise HTTPException(
            status_code=413,
            detail=f"单次录音不能超过 {settings.asr_max_audio_seconds} 秒",
        )
    try:
        await ensure_asr_loaded()
        started = time.perf_counter()
        async with gpu_lock:
            text = await run_gpu_call(asr.transcribe_sync, pcm16_to_float32(data))
        touch_asr_activity()
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"语音转写失败：{type(exc).__name__}: {exc}",
        ) from exc
    return {
        "text": text,
        "duration_seconds": round(duration, 2),
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }


@app.post("/api/asr/unload")
async def asr_unload() -> dict:
    cancel_asr_idle_timer()
    async with gpu_lock:
        await run_gpu_call(asr.unload)
        await run_gpu_call(qwen_tts.unload)
        await run_gpu_call(index_tts.unload)
    result = await asr_status()
    result["restarting"] = True
    asyncio.create_task(recycle_process_after_response())
    return result


@app.get("/api/voice-reference")
async def voice_reference_status() -> dict:
    metadata = load_clone_metadata(settings.voice_data_dir)
    return {
        "ready": active_tts().reference_ready,
        "source_name": metadata.get("source_name"),
        "duration_seconds": metadata.get("duration_seconds"),
    }


@app.post("/api/voice-reference")
async def upload_voice_reference(
    audio: UploadFile = File(...),
) -> dict:
    limit = settings.voice_upload_max_mb * 1024 * 1024
    data = await audio.read(limit + 1)
    await audio.close()
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"音频文件不能超过 {settings.voice_upload_max_mb} MB",
        )
    try:
        samples, sample_rate = decode_reference_audio(data)
        duration = len(samples) / sample_rate
        if duration < 3:
            raise ValueError("参考音频至少需要 3 秒，建议使用 5–15 秒")
        if duration > 30:
            raise ValueError("参考音频不能超过 30 秒，建议裁剪到 5–15 秒")
        audio_path = save_clone_reference(
            settings.voice_data_dir,
            samples,
            sample_rate,
            audio.filename or "reference-audio",
        )
        qwen_tts.set_reference(audio_path)
        index_tts.set_reference(audio_path)
        cosy_tts.set_reference(audio_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"参考音频保存失败：{type(exc).__name__}: {exc}",
        ) from exc
    return {
        "ready": True,
        "source_name": audio.filename or "reference-audio",
        "duration_seconds": round(duration, 2),
    }


async def send_json(websocket: WebSocket, payload: dict) -> None:
    await websocket.send_text(json.dumps(payload, ensure_ascii=False))


class VoiceSession:
    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.id = uuid.uuid4().hex
        self.vad = EnergyVAD()
        self.history: list[dict[str, str]] = []
        self.cancel = asyncio.Event()
        self.turn_task: asyncio.Task | None = None
        self.playback_active = False
        self.playback_suppressed_until = 0.0

    def allow_barge_in(self) -> bool:
        return bool(config_store.get()["models"].get("allow_barge_in", False))

    def set_playback_active(self, active: bool) -> None:
        self.playback_active = active
        if not active:
            # Speaker output can remain in the room briefly after playback.
            self.playback_suppressed_until = time.monotonic() + 0.45
        self.vad.reset()

    async def interrupt(self) -> None:
        self.cancel.set()
        current_task = asyncio.current_task()
        if (
            self.turn_task
            and self.turn_task is not current_task
            and not self.turn_task.done()
        ):
            self.turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.turn_task
        self.cancel = asyncio.Event()
        with contextlib.suppress(RuntimeError, WebSocketDisconnect):
            await send_json(self.websocket, {"type": "stop_audio"})

    async def process_audio(self, pcm: bytes) -> None:
        if not self.allow_barge_in() and (
            (self.turn_task is not None and not self.turn_task.done())
            or self.playback_active
            or time.monotonic() < self.playback_suppressed_until
        ):
            self.vad.reset()
            return
        event, utterance, rms = self.vad.feed(pcm)
        await send_json(self.websocket, {"type": "level", "value": min(rms * 12, 1.0)})
        if event == "start":
            await self.interrupt()
            await send_json(self.websocket, {"type": "state", "value": "listening"})
        elif event == "end" and utterance:
            stats = dict(self.vad.last_utterance_stats)
            self.turn_task = asyncio.create_task(self.run_audio_turn(utterance, stats))
        elif event == "reject":
            await send_json(self.websocket, {"type": "state", "value": "idle"})

    async def run_audio_turn(
        self,
        utterance: bytes,
        stats: dict[str, float | int] | None = None,
    ) -> None:
        await send_json(self.websocket, {"type": "state", "value": "transcribing"})
        started = time.perf_counter()
        await ensure_asr_loaded()
        async with gpu_lock:
            transcript = await run_gpu_call(asr.transcribe_sync, pcm16_to_float32(utterance))
        touch_asr_activity()
        compact = re.sub(r"[\s，。！？、,.!?~～…]+", "", transcript)
        filler_only = compact in {"嗯", "恩", "啊", "阿", "呃", "额", "唔", "哼"}
        low_voice_evidence = bool(
            stats
            and (
                int(stats.get("voiced_ms", 0)) < 550
                or float(stats.get("voiced_ratio", 0)) < 0.3
                or float(stats.get("snr_db", 0)) < 8.0
            )
        )
        if filler_only and low_voice_evidence:
            await send_json(self.websocket, {"type": "state", "value": "idle"})
            return
        await send_json(
            self.websocket,
            {
                "type": "transcript",
                "role": "user",
                "text": transcript,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        if transcript:
            await self.run_text_turn(transcript, transcript_sent=True)
        else:
            await send_json(self.websocket, {"type": "state", "value": "idle"})

    async def run_text_turn(self, text: str, transcript_sent: bool = False) -> None:
        if not transcript_sent:
            await send_json(
                self.websocket,
                {"type": "transcript", "role": "user", "text": text, "latency_ms": 0},
            )
        memory_config = config_store.get()["memory"]
        recalled = memory.recall(text, int(memory_config.get("recall_limit", 4))) if memory_config.get("enabled", True) else []
        memory_message = MemoryStore.prompt(recalled)
        self.history.append({"role": "user", "content": text})
        self.history = self.history[-16:]
        await send_json(self.websocket, {"type": "state", "value": "thinking"})

        full_text = ""
        sentence_buffer = SentenceBuffer()
        first_token_at: float | None = None
        started = time.perf_counter()
        try:
            llm_messages = ([{"role": "system", "content": memory_message}] if memory_message else []) + self.history
            async for token in llm.stream(llm_messages, self.cancel):
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                full_text += token
                await send_json(
                    self.websocket,
                    {"type": "assistant_delta", "text": token},
                )
                for sentence in sentence_buffer.push(token):
                    await self.speak(sentence)
            tail = sentence_buffer.flush()
            if tail and not self.cancel.is_set():
                await self.speak(tail)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await send_json(
                self.websocket,
                {"type": "error", "message": f"{type(exc).__name__}: {exc}"},
            )
        finally:
            if full_text and not self.cancel.is_set():
                self.history.append({"role": "assistant", "content": full_text})
                self.history = self.history[-16:]
                if memory_config.get("enabled", True):
                    await asyncio.to_thread(memory.add_turn, self.id, text, full_text)
            await send_json(
                self.websocket,
                {
                    "type": "assistant_done",
                    "latency_ms": round(((first_token_at or time.perf_counter()) - started) * 1000),
                },
            )
            await send_json(self.websocket, {"type": "state", "value": "idle"})

    async def speak(self, sentence: str) -> None:
        if self.cancel.is_set():
            return
        await send_json(self.websocket, {"type": "state", "value": "speaking"})
        started = time.perf_counter()
        await ensure_tts_loaded()
        tts = active_tts()
        async with gpu_lock:
            audio = await run_gpu_call(tts.synthesize_sync, sentence)
        if self.cancel.is_set():
            return
        await send_json(
            self.websocket,
            {
                "type": "audio",
                "data": base64.b64encode(audio).decode("ascii"),
                "text": sentence,
                "latency_ms": round((time.perf_counter() - started) * 1000),
            },
        )


VOICE_ENGINE = os.getenv("VOICE_ENGINE", "pipecat").strip().lower()


def _load_pipecat_session():
    """加载 Pipecat 会话入口；未启用或不可用时返回 None（回退旧实现）。

    延迟到用到才 import，这样 VOICE_ENGINE=legacy 时完全不依赖 pipecat，
    装不上/装坏了也不会把整个服务带崩。
    """
    if VOICE_ENGINE != "pipecat":
        return None
    try:
        from bot.session import serve_voice_socket
    except Exception as exc:  # pragma: no cover - 环境问题
        print(f"[voice] pipecat 不可用，回退旧会话实现：{type(exc).__name__}: {exc}")
        return None
    return serve_voice_socket


_PIPECAT_SESSION = _load_pipecat_session()


@app.websocket("/ws")
async def voice_socket(websocket: WebSocket) -> None:
    if _PIPECAT_SESSION is not None:
        # VOICE_ENGINE=pipecat（默认）：交给 Pipecat 流水线，协议不变。
        await _PIPECAT_SESSION(websocket)
        return
    await websocket.accept()
    session = VoiceSession(websocket)
    await send_json(
        websocket,
        {
            "type": "hello",
            "session_id": session.id,
            "speech_ready": models_ready.is_set(),
            "asr_loaded": asr.loaded,
            "voice_reference_ready": active_tts().reference_ready,
            "allow_barge_in": session.allow_barge_in(),
            "load_error": load_error,
        },
    )
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                await session.process_audio(message["bytes"])
                continue
            raw = message.get("text")
            if not raw:
                continue
            payload = json.loads(raw)
            action = payload.get("type")
            if action == "text":
                await session.interrupt()
                session.turn_task = asyncio.create_task(
                    session.run_text_turn(str(payload.get("text", "")).strip())
                )
            elif action == "interrupt":
                await session.interrupt()
            elif action == "playback_start":
                session.set_playback_active(True)
            elif action == "playback_end":
                session.set_playback_active(False)
            elif action == "clear":
                await session.interrupt()
                session.history.clear()
    except (WebSocketDisconnect, RuntimeError):
        await session.interrupt()
    finally:
        await session.interrupt()
