from __future__ import annotations

import os
import json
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

import sys
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src" / "loud_dictation")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from slash_paths import DEFAULT_MODEL
from workers.asr_decode import bounded_generate
from workers.asr_personal_adapter import apply as apply_personal_adapter


def _follow_parent():
    parent = int(os.environ["DICTATION_PARENT"])
    while os.getppid() == parent:
        time.sleep(1)
    os.kill(os.getpid(), signal.SIGTERM)


if os.getenv("DICTATION_PARENT"):
    threading.Thread(target=_follow_parent, daemon=True).start()


MODEL_PATH = os.getenv("ASR_MODEL", "").strip() or str(DEFAULT_MODEL)
processor = None
model = None
loaded_model_path: str | None = None
loaded_device: str | None = None
loaded_adapter: dict = {"version": "base", "state": "not_loaded"}
decode_warm = False
gpu_selection_verified=False
gpu_identity_attestation={"attested":False,"actual_uuid":"","actual_pci":""}
lock = threading.RLock()
app = FastAPI(title="Local Voice ASR Worker")


class LoadRequest(BaseModel):
    model_dir: str = MODEL_PATH
    device: Literal["cpu", "cuda"] = "cuda"


def _processor(model_path):
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    # preprocessor_config.json 声明的是通用 WhisperFeatureExtractor，丢了
    # Qwen3ASR 专属的 n_window 补零逻辑；1.7B 编码器硬性要求 mel 帧数
    # % (n_window*2)==0（如 142 帧直接 ValueError）。换回专用 FE。
    if not hasattr(processor.feature_extractor, "n_window"):
        processor.feature_extractor = Qwen3ASRFeatureExtractor.from_pretrained(
            model_path, local_files_only=True
        )
    return processor


def load_model(model_path: str, device: str) -> None:
    global processor, model, loaded_model_path, loaded_device, loaded_adapter, gpu_selection_verified, gpu_identity_attestation
    device = "cpu" if device == "cpu" else "cuda"
    model_path = str(Path(model_path).expanduser().resolve())
    with lock:
        if model is not None and loaded_model_path == model_path and loaded_device == device:
            return
        verified=False
        attestation={"attested":False,"actual_uuid":"","actual_pci":""}
        if device=="cuda":
            identity=os.getenv("DICTATION_GPU_ID","")
            if not identity or not torch.cuda.is_available() or torch.cuda.device_count()!=1:
                raise RuntimeError("未核实唯一目标GPU，请通过设备设置选择物理卡或使用CPU")
            props=torch.cuda.get_device_properties(0)
            backend=os.getenv("DICTATION_BACKEND","")
            selector=os.getenv("ROCR_VISIBLE_DEVICES" if backend=="rocm" else "CUDA_VISIBLE_DEVICES","")
            pci_id=os.getenv("DICTATION_GPU_PCI","")
            if not pci_id or not (identity.startswith("GPU-") and selector.lower()==identity.lower()
                                  or backend=="rocm" and identity.startswith("pci:") and selector=="0"):
                raise RuntimeError("目标物理卡的工作进程选择器与标识不一致")
            if backend=="rocm":
                actual=str(getattr(props,"gcnArchName","")).split(":",1)[0]
                expected=os.getenv("DICTATION_GPU_ARCH","")
                if expected and actual!=expected:
                    raise RuntimeError("ROCm 物理卡架构与探测不符")
                if actual!="gfx1100" and os.getenv("DICTATION_ALLOW_UNTESTED_ROCM")!="1":
                    raise RuntimeError("该ROCm架构未实测；需显式允许尝试才能加载")
            from dictation_devices import attest_properties
            attestation=attest_properties(identity,pci_id,props)
            verified=True
        if model is not None:
            unload_model()
        if processor is None or loaded_model_path != model_path:
            processor = _processor(model_path)
            loaded_model_path = model_path
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32 if device == "cpu" else torch.float16,
            device_map="cpu" if device == "cpu" else "cuda:0",
            attn_implementation="sdpa",
        ).eval()
        loaded_adapter = apply_personal_adapter(model, model_path, device)
        if loaded_adapter["state"] == "fallback":
            print("[personal-asr] rejected release; retaining base: " + loaded_adapter["reason"], flush=True)
        loaded_model_path = model_path
        loaded_device = device
        gpu_selection_verified=verified
        gpu_identity_attestation=attestation


def unload_model() -> None:
    global decode_warm
    global processor, model, loaded_model_path, loaded_device, loaded_adapter, gpu_selection_verified, gpu_identity_attestation
    with lock:
        gpu_selection_verified=False
        gpu_identity_attestation={"attested":False,"actual_uuid":"","actual_pci":""}
        decode_warm = False
        was_cuda = loaded_device == "cuda"
        processor = None
        model = None
        loaded_model_path = None
        loaded_device = None
        loaded_adapter = {"version": "base", "state": "not_loaded"}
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
        "gpu_id":os.getenv("DICTATION_GPU_ID",""),
        "gpu_pci":os.getenv("DICTATION_GPU_PCI",""),
        "gpu_selection_verified":gpu_selection_verified, # compatibility: selector bound, not independent UUID proof
        "gpu_selector_bound":gpu_selection_verified,
        "gpu_identity_attested":gpu_identity_attestation["attested"],
        "actual_gpu_uuid":gpu_identity_attestation["actual_uuid"],
        "actual_gpu_pci":gpu_identity_attestation["actual_pci"],
        "loaded": model is not None,
        "decode_warm": decode_warm,
        "model": loaded_model_path or MODEL_PATH,
        "device": loaded_device,
        "personal_adapter": dict(loaded_adapter),
        "precision": "fp32" if loaded_device == "cpu" else "fp16" if loaded_device else None,
        "cuda_available": loaded_device=="cuda" and gpu_selection_verified,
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


def _speech_inputs(audio, context_text):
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
    return processor.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=True, return_dict=True
    ).to(model.device, model.dtype)


@app.post("/warmup")
def warmup() -> dict:
    """Initialize GPU kernels once per load, without recording or decoding user text."""
    global decode_warm
    with lock, torch.inference_mode():
        if model is None or loaded_device != "cuda" or decode_warm:
            return {"warmed": False}
        # Two steps cover audio encoding, prefill and a cached decoder step.
        inputs = _speech_inputs(np.zeros(16000, dtype=np.float32), "")
        model.generate(**inputs, max_new_tokens=2, return_dict_in_generate=False)
        torch.cuda.synchronize()
        decode_warm = True
        return {"warmed": True}


@app.post("/transcribe")
async def transcribe(request: Request) -> dict:
    global decode_warm
    data = await request.body()
    if not data or len(data) % 4:
        raise HTTPException(status_code=400, detail="需要 16kHz 单声道 float32 PCM")
    started = time.monotonic()
    audio = np.frombuffer(data, dtype="<f4").copy()
    if len(audio) > 16000 * 60:
        raise HTTPException(status_code=413, detail="音频不能超过 60 秒")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1.0001:
        raise HTTPException(status_code=400, detail="PCM 样本必须是 [-1,1] 内的有限值")
    audio_meta = {"audio_ms": round(len(audio) / 16, 1),
                  "rms": round(float(np.sqrt(np.mean(audio * audio))), 6),
                  "peak": round(float(np.max(np.abs(audio))), 6),
                  "clip_fraction": round(float(np.mean(np.abs(audio) >= .999)), 6)}
    with lock, torch.inference_mode():
        if model is None or processor is None:
            raise HTTPException(status_code=503, detail="ASR 尚未加载")
        # 上下文偏置：bot 通过 X-ASR-Context 传最近几轮对话，拼进 system prompt。
        # Qwen3-ASR 是 LLM 架构，解码时会参考它纠正同音字/专有名词（鬼武者→鬼屋这类）。
        # header 必须 ASCII：bot 侧 URL-encode，这里解码。
        from urllib.parse import unquote

        context_text = unquote(request.headers.get("x-asr-context") or "").strip()[:400]
        inputs = _speech_inputs(audio, context_text)
        preview = request.headers.get("x-asr-preview") == "1"
        generated, decode_meta = bounded_generate(model, inputs, len(audio) / 16000, preview)
        decode_warm = True
        meta = {**audio_meta, **decode_meta, "preview": preview,
                "latency_ms": round((time.monotonic() - started) * 1000, 1)}
        # Anonymous technical metrics only; never log audio, prompt or transcript.
        if not preview and decode_meta["truncated"]:
            meta["outcome"] = "truncated"
            print("[asr] " + json.dumps(meta, ensure_ascii=False), flush=True)
            raise HTTPException(status_code=422, detail="ASR_TRUNCATED：输出达到生成长度限制，未提交不完整结果")
        try:
            decoded = processor.decode(generated, return_format="transcription_only")[0]
            text = "" if decoded is None else str(decoded).strip()
        except Exception as exc:
            meta.update(outcome="decode_exception", error_type=type(exc).__name__)
            print("[asr] " + json.dumps(meta, ensure_ascii=False), flush=True)
            raise
        meta.update(outcome="text" if text else "empty_text", text_chars=len(text))
        print("[asr] " + json.dumps(meta, ensure_ascii=False), flush=True)
    return {"text": text, "asr_meta": meta}



if __name__ == "__main__":
    import uvicorn

    if "--standby" in sys.argv:
        loaded_model_path = str(Path(MODEL_PATH).expanduser().resolve())
        processor = _processor(loaded_model_path)
        if os.getenv("DICTATION_BACKEND") == "rocm" and torch.version.hip:
            # Triton fingerprints its compiler (including libtriton) on first
            # use, even with warm filesystem caches. Populate its in-process
            # cache without invoking a GPU kernel or changing the cache key.
            try:
                from triton.runtime.cache import triton_key
                triton_key()
            except Exception as exc:
                print(f"[asr] optional Triton preload skipped: {type(exc).__name__}", flush=True)
        if torch.cuda.is_initialized():
            raise RuntimeError("standby unexpectedly initialized a GPU")
        print(f"[asr] standby pid={os.getpid()} device=uninitialized", flush=True)
        if sys.stdin.buffer.read(1) != b"1":
            sys.exit(0)
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("ASR_SERVICE_PORT", "8766")), log_level="warning")
