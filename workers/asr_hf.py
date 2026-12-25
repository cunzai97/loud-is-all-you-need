from __future__ import annotations

import os
import time
import signal


import threading
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import (
    Qwen3ASRFeatureExtractor,
)

from app.config_store import ConfigStore


def _follow_parent():
    parent = int(os.environ["DICTATION_PARENT"])
    while os.getppid() == parent:
        time.sleep(1)
    os.kill(os.getpid(), signal.SIGTERM)


if os.getenv("DICTATION_PARENT"):
    threading.Thread(target=_follow_parent, daemon=True).start()


_config = ConfigStore().get()
MODEL_PATH = os.getenv("ASR_MODEL", "").strip() or str(
    Path(_config["models"]["directory"]).expanduser() / "Qwen3-ASR-0.6B-hf"
)
processor = None
model = None
loaded_model_path: str | None = None
loaded_device: str | None = None
lock = threading.RLock()
app = FastAPI(title="Local Voice ASR Worker")


class LoadRequest(BaseModel):
    model_dir: str = MODEL_PATH
    device: Literal["cpu", "cuda"] = "cuda"


def load_model(model_path: str, device: str) -> None:
    global processor, model, loaded_model_path, loaded_device
    device = "cpu" if device == "cpu" else "cuda"
    model_path = str(Path(model_path).expanduser().resolve())
    with lock:
        if model is not None and loaded_model_path == model_path and loaded_device == device:
            return
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请改用 CPU")
        if device == "cuda" and os.getenv("DICTATION_BACKEND") == "rocm":
            if "gfx1100" not in str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")):
                raise RuntimeError("所选 ROCm 设备不是 gfx1100")
        unload_model()
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        # preprocessor_config.json 声明的是通用 WhisperFeatureExtractor，丢了
        # Qwen3ASR 专属的 n_window 补零逻辑；1.7B 编码器硬性要求 mel 帧数
        # % (n_window*2)==0（如 142 帧直接 ValueError）。换回专用 FE。
        if not hasattr(processor.feature_extractor, "n_window"):
            processor.feature_extractor = Qwen3ASRFeatureExtractor.from_pretrained(
                model_path, local_files_only=True
            )
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32 if device == "cpu" else torch.float16,
            device_map="cpu" if device == "cpu" else "cuda:0",
            attn_implementation="sdpa",
        ).eval()
        loaded_model_path = model_path
        loaded_device = device


def unload_model() -> None:
    global processor, model, loaded_model_path, loaded_device
    with lock:
        was_cuda = loaded_device == "cuda"
        processor = None
        model = None
        loaded_model_path = None
        loaded_device = None
        import gc

        gc.collect()
        if was_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except RuntimeError:
                pass


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "pid": os.getpid(),
        "instance": os.getenv("DICTATION_INSTANCE", ""),
        "backend": (
            "cpu"
            if os.getenv("DICTATION_BACKEND") == "cpu"
            else "rocm"
            if torch.version.hip
            else "cuda"
            if torch.version.cuda
            else "cpu"
        ),
        "gpu_name": torch.cuda.get_device_name(0) if loaded_device == "cuda" else "",
        "loaded": model is not None,
        "model": loaded_model_path or MODEL_PATH,
        "device": loaded_device,
        "precision": "fp32" if loaded_device == "cpu" else "fp16" if loaded_device else None,
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/load")
def load(payload: LoadRequest) -> dict:
    try:
        load_model(payload.model_dir, payload.device)
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"ASR 加载失败：{type(exc).__name__}: {exc}"
        ) from exc
    return health()


@app.post("/unload")
def unload() -> dict:
    unload_model()
    return health()


@app.post("/transcribe")
async def transcribe(request: Request) -> dict:
    data = await request.body()
    if not data or len(data) % 4:
        raise HTTPException(status_code=400, detail="需要 16kHz 单声道 float32 PCM")
    audio = np.frombuffer(data, dtype="<f4").copy()
    if len(audio) > 16000 * 60:
        raise HTTPException(status_code=413, detail="音频不能超过 60 秒")
    with lock, torch.inference_mode():
        if model is None or processor is None:
            raise HTTPException(status_code=503, detail="ASR 尚未加载")
        # 上下文偏置：bot 通过 X-ASR-Context 传最近几轮对话，拼进 system prompt。
        # Qwen3-ASR 是 LLM 架构，解码时会参考它纠正同音字/专有名词（鬼武者→鬼屋这类）。
        # header 必须 ASCII：bot 侧 URL-encode，这里解码。
        from urllib.parse import unquote

        context_text = unquote(request.headers.get("x-asr-context") or "").strip()[:400]
        if context_text:
            system_text = (
                f"Chinese\n对话上下文（仅用于纠正同音字和专有名词，不要朗读出来）：\n{context_text}"
            )
        else:
            system_text = "Chinese"

        # 与 apply_transcription_request 内部完全相同的结构（消息列表的列表，
        # transformers 5.13 靠 conversation[0] 是否为 list 判断批量），只是 system 更丰富。
        conversations = [
            [
                {"role": "system", "content": [{"type": "text", "text": system_text}]},
                {"role": "user", "content": [{"type": "audio", "audio": audio}]},
            ]
        ]
        inputs = processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(model.device, model.dtype)
        output = model.generate(
            **inputs, max_new_tokens=48 if request.headers.get("x-asr-preview") == "1" else 256
        )
        generated = output[:, inputs["input_ids"].shape[1] :]
        text = processor.decode(generated, return_format="transcription_only")[0]
    return {"text": str(text).strip()}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("ASR_SERVICE_PORT", "8766")))
