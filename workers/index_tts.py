from __future__ import annotations

import gc
import io
import os
import sys
import threading
import wave
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field


INDEX_TTS_REPO = Path(
    os.getenv("INDEX_TTS_REPO", "/home/pan/work/index-tts")
).expanduser()
DEFAULT_MODEL_DIR = Path(
    os.getenv(
        "INDEX_TTS_MODEL",
        str(Path.home() / ".local/share/local-voice-ai/models/IndexTTS-2.5"),
    )
).expanduser()

model = None
loaded_model_dir: Path | None = None
loaded_device: str | None = None
load_error: str | None = None
compile_error: str | None = None
lock = threading.RLock()
# 上一句用的参考音频指纹（路径, mtime, 大小），用来发现“同路径、内容已换”。
reference_signature: tuple[str, int, int] | None = None
app = FastAPI(title="Local Voice IndexTTS-2.5 Worker")


class LoadRequest(BaseModel):
    model_dir: str
    device: Literal["cpu", "cuda"] = "cuda"
    reference_audio: str | None = None


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    reference_audio: str
    language: str = "ZH"
    duration_factor: float = Field(default=1.0, ge=0.5, le=2.0)
    auto_emotion: bool = True
    emotion_text: str | None = Field(default=None, max_length=300)
    emotion_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    # 8 维情感向量 [高兴, 愤怒, 悲伤, 恐惧, 反感, 低落, 惊讶, 平静]。
    # 给了向量就直接用它，不再走 QwenEmotion 文本判定（后者会把正文当成分类对象，
    # 正文里只要有“发火/不高兴”就判 angry 0.85，句间乱摆，也就是用户听到的“一惊一炸”）。
    emotion_vector: list[float] | None = Field(default=None, min_length=8, max_length=8)


def emotion_model_files_ready(path: Path) -> bool:
    required = (
        "qwen0.6bemo4-merge/config.json",
        "qwen0.6bemo4-merge/model.safetensors",
        "qwen0.6bemo4-merge/tokenizer.json",
    )
    return all((path / name).is_file() for name in required)


def model_files_ready(path: Path) -> bool:
    required = (
        "config.yaml",
        "gpt.pth",
        "s2mel.pth",
        "codec.pth",
    )
    return all((path / name).is_file() for name in required) and emotion_model_files_ready(path)


def env_enabled(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def load_model(path: Path, device: str, reference_audio: str | None = None) -> None:
    global model, loaded_model_dir, loaded_device, load_error, compile_error, reference_signature
    path = path.expanduser().resolve()
    device_name = "cpu" if device == "cpu" else "cuda:0"
    with lock:
        if model is not None and loaded_model_dir == path and loaded_device == device:
            return
        if not model_files_ready(path):
            raise FileNotFoundError(f"IndexTTS-2.5 模型不完整：{path}")
        unload_model()
        if not (INDEX_TTS_REPO / "indextts/infer_v2_5.py").is_file():
            raise FileNotFoundError(f"IndexTTS 运行库不存在：{INDEX_TTS_REPO}")
        sys.path.insert(0, str(INDEX_TTS_REPO))
        os.environ["HF_HUB_CACHE"] = str(path / "hf_cache")
        try:
            from indextts.infer_v2_5 import IndexTTS2

            use_s2mel_fp16 = device == "cuda" and env_enabled("INDEX_TTS_S2MEL_FP16", True)
            use_torch_compile = device == "cuda" and env_enabled("INDEX_TTS_TORCH_COMPILE", True)
            model = IndexTTS2(
                cfg_path=str(path / "config.yaml"),
                model_dir=str(path),
                use_bf16=False,
                use_fp16=device == "cuda",
                use_codec_fp16=False,
                use_s2mel_fp16=use_s2mel_fp16,
                use_vocoder_fp16=False,
                device=device_name,
                use_cuda_kernel=False,
                use_deepspeed=False,
                use_accel=False,
                use_torch_compile=use_torch_compile,
                use_qwen_emo=True,
            )

            # torch.compile is lazy. Compile during model loading so the first
            # spoken reply does not unexpectedly pay the one-time 10-20s cost.
            # A real synthesis call supplies representative tensor layouts; a
            # synthetic estimator call causes Dynamo to compile another graph.
            compile_error = None
            reference = Path(reference_audio).expanduser() if reference_audio else None
            if use_torch_compile and reference is not None and reference.is_file():
                try:
                    model.infer(
                        spk_audio_prompt=str(reference),
                        text="很高兴见到你，我们来聊聊天吧。",
                        output_path=None,
                        lang="ZH",
                        emo_vector=[0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3],
                        emo_alpha=1.0,
                        interval_silence=0,
                        verbose=False,
                    )
                    # warm-up 已经用当前参考算过条件，记下指纹避免首句重复计算。
                    reference_signature = prompt_signature(reference)
                except Exception as exc:
                    compile_error = f"{type(exc).__name__}: {exc}"
                    print(f">> S2Mel torch.compile warm-up failed; falling back to eager mode: {compile_error}")
                    estimator = model.s2mel.models["cfm"].estimator
                    if hasattr(estimator, "_orig_mod"):
                        model.s2mel.models["cfm"].estimator = estimator._orig_mod
                    model.use_torch_compile = False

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
    global model, loaded_model_dir, loaded_device, reference_signature
    with lock:
        was_cuda = loaded_device == "cuda"
        model = None
        loaded_model_dir = None
        loaded_device = None
        reference_signature = None
        gc.collect()
        try:
            import torch

            if was_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except (ImportError, RuntimeError):
            pass


def prompt_signature(path: Path) -> tuple[str, int, int]:
    try:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (str(path), 0, 0)


# IndexTTS-2.5 内部按参考音频的“路径字符串”缓存说话人条件
# （indextts/infer_v2_5.py: cache_spk_cond / cache_spk_audio_prompt 等）。
# 我们的参考永远落在同一个 reference.wav 上，用户重新导入后路径没变、内容变了，
# 不主动清缓存就会一直用旧音色——页面看着“导入成功”，声音却没换。
_PROMPT_CACHE_ATTRS = (
    "cache_spk_cond",
    "cache_spk_audio_prompt",
    "cache_s2mel_style",
    "cache_s2mel_prompt",
    "cache_emo_cond",
    "cache_emo_audio_prompt",
    "cache_mel",
)


def invalidate_prompt_cache(current, reference: Path) -> None:
    """参考音频内容变了就清掉 IndexTTS 的音色缓存。"""
    global reference_signature
    signature = prompt_signature(reference)
    if signature == reference_signature:
        return
    for name in _PROMPT_CACHE_ATTRS:
        if hasattr(current, name):
            setattr(current, name, None)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except (ImportError, RuntimeError):
        pass
    if reference_signature is not None:
        print(f">> 参考音频已更换（{reference.name}），已清除 IndexTTS 音色缓存")
    reference_signature = signature


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = np.asarray(samples)
    if pcm.ndim == 2:
        pcm = pcm[:, 0]
    if pcm.dtype != np.int16:
        pcm = np.clip(pcm, -32768, 32767).astype("<i2")
    else:
        pcm = pcm.astype("<i2", copy=False)
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    return output.getvalue()


@app.get("/health")
def health() -> dict:
    path = loaded_model_dir or DEFAULT_MODEL_DIR
    compiled = bool(model is not None and getattr(model, "use_torch_compile", False))
    s2mel_fp16 = bool(model is not None and getattr(model, "use_s2mel_fp16", False))
    return {
        "ok": True,
        "loaded": model is not None,
        "model_dir": str(path),
        "model_available": model_files_ready(path),
        "precision": (
            "gpt-fp16/s2mel-fp16/codec-vocoder-fp32"
            if loaded_device == "cuda" and s2mel_fp16
            else "gpt-fp16/acoustic-fp32"
            if loaded_device == "cuda"
            else "fp32"
        ),
        "torch_compile": compiled,
        "compile_error": compile_error,
        "emotion_model": "qwen0.6bemo4-merge",
        "emotion_model_available": emotion_model_files_ready(path),
        "emotion_model_loaded": bool(model is not None and model.qwen_emo is not None),
        "device": loaded_device,
        "error": load_error,
    }


@app.post("/load")
def load(payload: LoadRequest) -> dict:
    try:
        load_model(Path(payload.model_dir), payload.device, payload.reference_audio)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"IndexTTS-2.5 加载失败：{type(exc).__name__}: {exc}",
        ) from exc
    return health()


@app.post("/unload")
def unload() -> dict:
    unload_model()
    return health()


@app.post("/synthesize")
def synthesize(payload: SynthesisRequest) -> Response:
    reference = Path(payload.reference_audio).expanduser()
    if not reference.is_file():
        raise HTTPException(status_code=400, detail="参考音频不存在")
    with lock:
        if model is None:
            raise HTTPException(status_code=503, detail="IndexTTS-2.5 尚未加载")
        try:
            invalidate_prompt_cache(model, reference)
            vector = payload.emotion_vector
            emotion_text = (payload.emotion_text or "").strip()
            # 注意：不要把正文拼进来。QwenEmotion 是“文本情感分类”模型，
            # 给它正文等于让它给正文本身分类，描述的语气会被完全忽略。
            if vector is not None:
                emotion_text = ""
            use_emo_text = payload.auto_emotion or bool(emotion_text)
            if vector is not None:
                use_emo_text = False
            result = model.infer(
                spk_audio_prompt=str(reference),
                text=payload.text.strip(),
                output_path=None,
                lang=payload.language,
                duration_factor=payload.duration_factor,
                use_emo_text=use_emo_text,
                emo_text=emotion_text or None,
                emo_vector=vector,
                emo_alpha=payload.emotion_alpha,
                verbose=False,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"IndexTTS-2.5 合成失败：{type(exc).__name__}: {exc}",
            ) from exc
    if not isinstance(result, tuple) or len(result) != 2:
        raise HTTPException(status_code=500, detail="IndexTTS-2.5 未返回有效音频")
    sample_rate, samples = result
    return Response(content=wav_bytes(samples, int(sample_rate)), media_type="audio/wav")
