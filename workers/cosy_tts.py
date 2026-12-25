from __future__ import annotations

import gc
import io
import os
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


COSYVOICE_REPO = Path(
    os.getenv("COSYVOICE_REPO", "/home/pan/work/CosyVoice")
).expanduser()
DEFAULT_MODEL_DIR = Path(
    os.getenv(
        "COSY_TTS_MODEL",
        str(
            Path.home()
            / ".local/share/local-voice-ai/models/Fun-CosyVoice3-0.5B-2512"
        ),
    )
).expanduser()

for import_root in (COSYVOICE_REPO, COSYVOICE_REPO / "third_party/Matcha-TTS"):
    value = str(import_root)
    if value not in sys.path:
        sys.path.insert(0, value)

model = None
loaded_model_dir: Path | None = None
loaded_device: str | None = None
load_error: str | None = None
last_synthesis: dict[str, float] = {}
lock = threading.RLock()
app = FastAPI(title="Local Voice Fun-CosyVoice3 Worker")


class LoadRequest(BaseModel):
    model_dir: str
    device: Literal["cpu", "cuda"] = "cuda"


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    reference_audio: str
    instruction: str = ""
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


def model_files_ready(path: Path) -> bool:
    required = (
        "cosyvoice3.yaml",
        "llm.pt",
        "flow.pt",
        "hift.pt",
        "campplus.onnx",
        "speech_tokenizer_v3.onnx",
        "CosyVoice-BlankEN/model.safetensors",
    )
    return all((path / name).is_file() for name in required)


def load_model(path: Path, device: str) -> None:
    global model, loaded_model_dir, loaded_device, load_error
    path = path.expanduser().resolve()
    with lock:
        if model is not None and loaded_model_dir == path and loaded_device == device:
            return
        if not model_files_ready(path):
            raise FileNotFoundError(f"Fun-CosyVoice3 模型不完整：{path}")
        if not (COSYVOICE_REPO / "cosyvoice/cli/cosyvoice.py").is_file():
            raise FileNotFoundError(f"CosyVoice 运行库不存在：{COSYVOICE_REPO}")
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        unload_model()
        try:
            from cosyvoice.cli.cosyvoice import AutoModel

            model = AutoModel(
                model_dir=str(path),
                load_trt=False,
                load_vllm=False,
                fp16=device == "cuda",
            )
            loaded_model_dir = path
            loaded_device = device
            load_error = None
        except Exception as exc:
            model = None
            loaded_model_dir = None
            loaded_device = None
            load_error = f"{type(exc).__name__}: {exc}"
            raise


def unload_model() -> None:
    global model, loaded_model_dir, loaded_device
    with lock:
        was_cuda = loaded_device == "cuda"
        model = None
        loaded_model_dir = None
        loaded_device = None
        gc.collect()
        try:
            import torch

            if was_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except (ImportError, RuntimeError):
            pass


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = (np.clip(values, -1.0, 1.0) * 32767.0).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    return output.getvalue()


def instruction_prompt(value: str) -> str:
    instruction = value.strip() or "请用自然、亲切、富有感情、适合实时对话的中文语气表达。"
    if "<|endofprompt|>" in instruction:
        return instruction
    return f"You are a helpful assistant. {instruction}<|endofprompt|>"


@app.get("/health")
def health() -> dict:
    path = loaded_model_dir or DEFAULT_MODEL_DIR
    return {
        "ok": True,
        "loaded": model is not None,
        "model_dir": str(path),
        "model_available": model_files_ready(path),
        "precision": "fp16" if loaded_device == "cuda" else "fp32",
        "device": loaded_device,
        "last_synthesis": last_synthesis,
        "error": load_error,
    }


@app.post("/load")
def load(payload: LoadRequest) -> dict:
    try:
        load_model(Path(payload.model_dir), payload.device)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Fun-CosyVoice3 加载失败：{type(exc).__name__}: {exc}",
        ) from exc
    return health()


@app.post("/unload")
def unload() -> dict:
    unload_model()
    return health()


@app.post("/synthesize")
def synthesize(payload: SynthesisRequest) -> Response:
    global last_synthesis
    reference = Path(payload.reference_audio).expanduser()
    if not reference.is_file():
        raise HTTPException(status_code=400, detail="参考音频不存在")
    with lock:
        if model is None:
            raise HTTPException(status_code=503, detail="Fun-CosyVoice3 尚未加载")
        started = time.perf_counter()
        try:
            chunks = [
                item["tts_speech"].detach().cpu()
                for item in model.inference_instruct2(
                    payload.text.strip(),
                    instruction_prompt(payload.instruction),
                    str(reference),
                    stream=False,
                    speed=payload.speed,
                )
            ]
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Fun-CosyVoice3 合成失败：{type(exc).__name__}: {exc}",
            ) from exc
    if not chunks:
        raise HTTPException(status_code=500, detail="Fun-CosyVoice3 未返回有效音频")
    import torch

    samples = torch.cat(chunks, dim=1).numpy().reshape(-1)
    elapsed = time.perf_counter() - started
    duration = len(samples) / int(model.sample_rate)
    last_synthesis = {
        "elapsed_seconds": round(elapsed, 3),
        "audio_seconds": round(duration, 3),
        "rtf": round(elapsed / max(duration, 0.001), 3),
    }
    return Response(
        content=wav_bytes(samples, int(model.sample_rate)),
        media_type="audio/wav",
        headers={
            "X-TTS-Elapsed": str(last_synthesis["elapsed_seconds"]),
            "X-TTS-Audio-Duration": str(last_synthesis["audio_seconds"]),
            "X-TTS-RTF": str(last_synthesis["rtf"]),
        },
    )
