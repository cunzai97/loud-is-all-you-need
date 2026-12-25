from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import json
import math
import os
import re
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bot.emotion_map import emotion_vector


def decode_reference_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an uploaded audio file to finite mono float32 samples."""
    import soundfile as sf

    try:
        samples, sample_rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        samples = np.mean(samples, axis=1, dtype=np.float32)
    except Exception as soundfile_error:
        try:
            import av

            chunks: list[np.ndarray] = []
            with av.open(io.BytesIO(data)) as container:
                stream = next((item for item in container.streams if item.type == "audio"), None)
                if stream is None:
                    raise ValueError("文件中没有音频轨道")
                sample_rate = int(stream.codec_context.sample_rate or 48000)
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=sample_rate)
                for frame in container.decode(stream):
                    for converted in resampler.resample(frame):
                        chunks.append(converted.to_ndarray().reshape(-1).astype(np.float32))
                for converted in resampler.resample(None):
                    chunks.append(converted.to_ndarray().reshape(-1).astype(np.float32))
            samples = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        except Exception as av_error:
            raise ValueError("无法读取音频；M4A/AAC 需要浏览器转换或 PyAV 解码支持") from av_error
    if sample_rate < 8000 or sample_rate > 192000 or samples.size == 0:
        raise ValueError("参考音频的采样率或内容无效")
    if not np.isfinite(samples).all():
        raise ValueError("参考音频包含无效采样")
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4:
        raise ValueError("参考音频几乎没有声音")
    return np.clip(samples, -1.0, 1.0), int(sample_rate)


def save_clone_reference(
    directory: Path,
    samples: np.ndarray,
    sample_rate: int,
    source_name: str,
) -> Path:
    """Persist the validated reference atomically as a local WAV."""
    directory.mkdir(parents=True, exist_ok=True)
    audio_path = directory / "reference.wav"
    metadata_path = directory / "metadata.json"
    audio_tmp = directory / ".reference.wav.tmp"
    metadata_tmp = directory / ".metadata.json.tmp"
    audio_tmp.write_bytes(wav_bytes(samples, sample_rate))
    metadata_tmp.write_text(
        json.dumps(
            {
                "source_name": Path(source_name).name,
                "duration_seconds": round(len(samples) / sample_rate, 2),
                "sample_rate": sample_rate,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(audio_tmp, audio_path)
    os.replace(metadata_tmp, metadata_path)
    return audio_path


def load_clone_metadata(directory: Path) -> dict:
    path = directory / "metadata.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def pcm16_to_float32(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    samples = np.asarray(samples, dtype=np.float32)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    return output.getvalue()


class EnergyVAD:
    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        try:
            import webrtcvad

            # Mode 3 rejects too much quiet/soft speech on ordinary desktop
            # microphones. Mode 2 still filters room noise without forcing the
            # user to raise their voice.
            self.voice_detector = webrtcvad.Vad(2)
        except ImportError:
            self.voice_detector = None
        self.last_utterance_stats: dict[str, float | int] = {}
        # Start near a quiet-room floor. The old 0.008 seed combined with a
        # 2.2x multiplier required roughly -35 dBFS before calibration.
        self.noise_rms = 0.003
        self.reset()

    def _contains_voice(self, data: bytes) -> bool:
        if self.voice_detector is None:
            return True
        frame_bytes = self.sample_rate * 2 * 20 // 1000
        frames = [
            data[offset : offset + frame_bytes]
            for offset in range(0, len(data) - frame_bytes + 1, frame_bytes)
        ]
        if not frames:
            return False
        voiced = sum(
            self.voice_detector.is_speech(frame, self.sample_rate) for frame in frames
        )
        return voiced >= max(1, (len(frames) + 1) // 2)

    def _is_low_frequency_noise(self, samples: np.ndarray) -> bool:
        if samples.size < 160:
            return False
        centered = samples - float(np.mean(samples))
        power = np.abs(np.fft.rfft(centered * np.hanning(samples.size))) ** 2
        total = float(np.sum(power)) + 1e-12
        frequencies = np.fft.rfftfreq(samples.size, d=1.0 / self.sample_rate)
        low_ratio = float(np.sum(power[frequencies < 120])) / total
        dominant_bins = min(3, power.size)
        tonal_ratio = float(np.sum(np.partition(power, -dominant_bins)[-dominant_bins:])) / total
        return low_ratio > 0.9 or tonal_ratio > 0.95

    def reset(self) -> None:
        self.active = False
        self.speech_ms = 0
        self.silence_ms = 0
        self.voiced_ms = 0
        self.peak_rms = 0.0
        self.pre_roll = bytearray()
        self.utterance = bytearray()

    def feed(self, data: bytes) -> tuple[str | None, bytes | None, float]:
        samples = pcm16_to_float32(data)
        if samples.size == 0:
            return None, None, 0.0
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        duration_ms = int(samples.size * 1000 / self.sample_rate)
        if self.voice_detector is None:
            threshold = max(0.008, self.noise_rms * 2.5)
        else:
            threshold = max(0.005, self.noise_rms * 1.8)
        speech = (
            rms >= threshold
            and self._contains_voice(data)
            and not self._is_low_frequency_noise(samples)
        )

        if not self.active and not speech:
            self.noise_rms = self.noise_rms * 0.95 + rms * 0.05

        if not self.active:
            self.pre_roll.extend(data)
            max_pre_roll = int(self.sample_rate * 2 * 0.5)
            if len(self.pre_roll) > max_pre_roll:
                del self.pre_roll[:-max_pre_roll]
            if speech:
                self.speech_ms += duration_ms
                if self.speech_ms >= 170:
                    self.active = True
                    self.utterance.extend(self.pre_roll)
                    self.voiced_ms = self.speech_ms
                    self.peak_rms = rms
                    self.pre_roll.clear()
                    return "start", None, rms
            else:
                self.speech_ms = 0
            return None, None, rms

        self.utterance.extend(data)
        self.peak_rms = max(self.peak_rms, rms)
        if speech:
            self.voiced_ms += duration_ms
            self.silence_ms = 0
        else:
            self.silence_ms += duration_ms

        utterance_ms = len(self.utterance) * 1000 // (self.sample_rate * 2)
        if self.silence_ms >= 800 or utterance_ms >= 20000:
            result = bytes(self.utterance)
            stats: dict[str, float | int] = {
                "duration_ms": utterance_ms,
                "voiced_ms": self.voiced_ms,
                "voiced_ratio": round(self.voiced_ms / max(utterance_ms, 1), 3),
                "noise_rms": round(self.noise_rms, 6),
                "peak_rms": round(self.peak_rms, 6),
                "snr_db": round(
                    20 * math.log10(max(self.peak_rms, 1e-6) / max(self.noise_rms, 1e-6)),
                    1,
                ),
            }
            self.reset()
            self.last_utterance_stats = stats
            if utterance_ms >= 500 and int(stats["voiced_ms"]) >= 170 and float(stats["voiced_ratio"]) >= 0.15:
                return "end", result, rms
            return "reject", None, rms
        return None, None, rms


class ASRService:
    def __init__(self, model_name: str, service_url: str = "", device: str = "cuda") -> None:
        self.model_name = model_name
        self.service_url = service_url.rstrip("/")
        self.device = self._normalize_device(device)
        self.model = None
        self.remote_loaded = False
        self.lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        with self.lock:
            return self.remote_loaded if self.service_url else self.model is not None

    @staticmethod
    def _normalize_device(device: str) -> str:
        return "cpu" if device == "cpu" else "cuda"

    def set_runtime(self, model_name: str, device: str) -> None:
        with self.lock:
            self.model_name = model_name
            self.device = self._normalize_device(device)
            self.remote_loaded = False

    def available(self) -> bool:
        """Return whether the ASR worker can currently accept requests."""
        if not self.service_url:
            return self.loaded
        try:
            import httpx

            response = httpx.get(f"{self.service_url}/health", timeout=2)
            response.raise_for_status()
            status = response.json()
            with self.lock:
                self.remote_loaded = bool(status.get("loaded"))
            return bool(status.get("ok"))
        except Exception:
            return False

    def load(self) -> None:
        with self.lock:
            if self.service_url:
                import httpx
                response = httpx.post(
                    f"{self.service_url}/load",
                    json={"model_dir": self.model_name, "device": self.device},
                    timeout=600,
                )
                response.raise_for_status()
                self.remote_loaded = bool(response.json().get("loaded"))
                return
            if self.model is not None:
                return
            from qwen_asr import Qwen3ASRModel

            torch_dtype = torch.float32 if self.device == "cpu" else torch.float16
            device_map = "cpu" if self.device == "cpu" else "cuda:0"
            self.model = Qwen3ASRModel.from_pretrained(
                self.model_name,
                dtype=torch_dtype,
                device_map=device_map,
                attn_implementation="sdpa",
                max_inference_batch_size=1,
                max_new_tokens=256,
            )

    def unload(self) -> None:
        with self.lock:
            if self.service_url:
                try:
                    import httpx

                    with contextlib.suppress(Exception):
                        httpx.post(f"{self.service_url}/unload", timeout=120).raise_for_status()
                finally:
                    self.remote_loaded = False
                return
            if self.model is None:
                return
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                with contextlib.suppress(RuntimeError):
                    torch.cuda.ipc_collect()

    def transcribe_sync(self, audio: np.ndarray) -> str:
        with self.lock, torch.inference_mode():
            if self.service_url:
                import httpx
                response = httpx.post(
                    f"{self.service_url}/transcribe",
                    content=np.asarray(audio, dtype="<f4").tobytes(),
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=120,
                )
                response.raise_for_status()
                return str(response.json().get("text", "")).strip()
            if self.model is None:
                raise RuntimeError("ASR model is not loaded")
            result = self.model.transcribe(
                audio=(audio, 16000),
                language="Chinese",
                return_time_stamps=False,
            )
        if not result:
            return ""
        return str(result[0].text).strip()

    async def transcribe(self, data: bytes) -> str:
        audio = pcm16_to_float32(data)
        return await asyncio.to_thread(self.transcribe_sync, audio)


class TTSService:
    def __init__(
        self,
        model_path: str,
        device: str,
        dtype: str,
        ref_audio: str = "",
        ref_text: str = "",
        x_vector_only: bool = False,
        voice_data_dir: Path | None = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.ref_audio = ref_audio
        self.ref_text = ref_text
        self.x_vector_only = x_vector_only
        self.voice_data_dir = voice_data_dir
        self.model = None
        self.lock = threading.RLock()
        if not self.ref_audio and self.voice_data_dir is not None:
            saved_audio = self.voice_data_dir / "reference.wav"
            if saved_audio.is_file():
                self.ref_audio = str(saved_audio)

    @property
    def loaded(self) -> bool:
        with self.lock:
            return self.model is not None

    @property
    def model_available(self) -> bool:
        return Path(self.model_path).expanduser().exists()

    def available(self) -> bool:
        return True

    def set_runtime(self, model_path: str, device: str, dtype: str | None = None) -> None:
        with self.lock:
            self.model_path = model_path
            self.device = "cpu" if device == "cpu" else "cuda:0"
            self.dtype = dtype or ("float32" if device == "cpu" else "float16")

    def load(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            from qwen_tts import Qwen3TTSModel

            torch_dtype = getattr(torch, self.dtype)
            self.model = Qwen3TTSModel.from_pretrained(
                self.model_path,
                device_map=self.device,
                dtype=torch_dtype,
                attn_implementation="eager",
            )

    def unload(self) -> None:
        with self.lock:
            was_cuda = self.model is not None and self.device != "cpu"
            self.model = None
            gc.collect()
            if was_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()
                with contextlib.suppress(RuntimeError):
                    torch.cuda.ipc_collect()

    @property
    def reference_ready(self) -> bool:
        return bool(self.ref_audio and Path(self.ref_audio).is_file())

    def set_reference(self, path: Path) -> None:
        self.ref_audio = str(path)
        self.ref_text = ""
        self.x_vector_only = True

    def synthesize_sync(self, text: str) -> bytes:
        if not self.reference_ready:
            raise RuntimeError("尚未导入参考音频")
        clean = re.sub(r"[*#`_>\[\]{}|]", "", text).strip()
        with self.lock, torch.inference_mode():
            if self.model is None:
                raise RuntimeError("TTS model is not loaded")
            samples, sample_rate = self.model.generate_voice_clone(
                text=clean,
                language="Chinese",
                ref_audio=self.ref_audio,
                x_vector_only_mode=True,
                non_streaming_mode=True,
                max_new_tokens=1024,
            )
        return wav_bytes(samples[0], sample_rate)

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self.synthesize_sync, text)


class IndexTTSService:
    def __init__(
        self,
        model_path: str,
        service_url: str,
        device: str = "cuda",
        ref_audio: str = "",
        instruction: str = "",
        voice_data_dir: Path | None = None,
    ) -> None:
        self.model_path = model_path
        self.service_url = service_url.rstrip("/")
        self.device = "cpu" if device == "cpu" else "cuda"
        self.ref_audio = ref_audio
        self.instruction = instruction.strip()
        self.voice_data_dir = voice_data_dir
        self.remote_loaded = False
        self.lock = threading.RLock()
        if not self.ref_audio and self.voice_data_dir is not None:
            saved_audio = self.voice_data_dir / "reference.wav"
            if saved_audio.is_file():
                self.ref_audio = str(saved_audio)

    @property
    def loaded(self) -> bool:
        with self.lock:
            return self.remote_loaded

    @property
    def model_available(self) -> bool:
        return (Path(self.model_path).expanduser() / "config.yaml").is_file()

    @property
    def reference_ready(self) -> bool:
        return bool(self.ref_audio and Path(self.ref_audio).is_file())

    def available(self) -> bool:
        try:
            import httpx

            response = httpx.get(f"{self.service_url}/health", timeout=2)
            response.raise_for_status()
            status = response.json()
            with self.lock:
                self.remote_loaded = bool(status.get("loaded"))
            return bool(status.get("ok"))
        except Exception:
            return False

    def set_model_path(self, path: str) -> None:
        with self.lock:
            if self.model_path != path:
                self.model_path = path
                self.remote_loaded = False

    def set_runtime(self, path: str, device: str) -> None:
        with self.lock:
            self.model_path = path
            self.device = "cpu" if device == "cpu" else "cuda"
            self.remote_loaded = False

    def set_reference(self, path: Path) -> None:
        self.ref_audio = str(path)

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction.strip()

    def load(self) -> None:
        with self.lock:
            if self.remote_loaded:
                return
            import httpx

            response = httpx.post(
                f"{self.service_url}/load",
                json={
                    "model_dir": self.model_path,
                    "device": self.device,
                    "reference_audio": self.ref_audio or None,
                },
                timeout=600,
            )
            response.raise_for_status()
            self.remote_loaded = bool(response.json().get("loaded"))

    def unload(self) -> None:
        with self.lock:
            try:
                import httpx

                with contextlib.suppress(Exception):
                    httpx.post(f"{self.service_url}/unload", timeout=120).raise_for_status()
            finally:
                self.remote_loaded = False

    def synthesize_sync(self, text: str) -> bytes:
        if not self.reference_ready:
            raise RuntimeError("尚未导入参考音频")
        with self.lock:
            if not self.remote_loaded:
                raise RuntimeError("IndexTTS-2.5 尚未加载")
            import httpx

            response = httpx.post(
                f"{self.service_url}/synthesize",
                json={
                    "text": text,
                    "reference_audio": self.ref_audio,
                    "language": "ZH",
                    "duration_factor": 1.0,
                    # 与 Pipecat 路径一致：直接给情感向量，不走模型的文本情感判定
                    # （见 bot/emotion_map.py：QwenEmotion 是分类模型，会把正文当成
                    # 分类对象，情绪在句间大幅摆动）。
                    "auto_emotion": False,
                    "emotion_vector": emotion_vector(self.instruction),
                    "emotion_alpha": 1.0,
                },
                timeout=600,
            )
            if response.is_error:
                try:
                    detail = str(response.json().get("detail", "")).strip()
                except Exception:
                    detail = ""
                if detail:
                    raise RuntimeError(detail)
            response.raise_for_status()
            return response.content

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self.synthesize_sync, text)


class CosyVoiceTTSService:
    def __init__(
        self,
        model_path: str,
        service_url: str,
        device: str = "cuda",
        ref_audio: str = "",
        instruction: str = "",
        voice_data_dir: Path | None = None,
    ) -> None:
        self.model_path = model_path
        self.service_url = service_url.rstrip("/")
        self.device = "cpu" if device == "cpu" else "cuda"
        self.ref_audio = ref_audio
        self.instruction = instruction.strip()
        self.voice_data_dir = voice_data_dir
        self.remote_loaded = False
        self.lock = threading.RLock()
        if not self.ref_audio and self.voice_data_dir is not None:
            saved_audio = self.voice_data_dir / "reference.wav"
            if saved_audio.is_file():
                self.ref_audio = str(saved_audio)

    @property
    def loaded(self) -> bool:
        with self.lock:
            return self.remote_loaded

    @property
    def model_available(self) -> bool:
        root = Path(self.model_path).expanduser()
        required = (
            "cosyvoice3.yaml",
            "llm.pt",
            "flow.pt",
            "hift.pt",
            "campplus.onnx",
            "speech_tokenizer_v3.onnx",
            "CosyVoice-BlankEN/model.safetensors",
        )
        return all((root / name).is_file() for name in required)

    @property
    def reference_ready(self) -> bool:
        return bool(self.ref_audio and Path(self.ref_audio).is_file())

    def available(self) -> bool:
        try:
            import httpx

            response = httpx.get(f"{self.service_url}/health", timeout=2)
            response.raise_for_status()
            status = response.json()
            with self.lock:
                self.remote_loaded = bool(status.get("loaded"))
            return bool(status.get("ok"))
        except Exception:
            return False

    def set_runtime(self, path: str, device: str) -> None:
        with self.lock:
            self.model_path = path
            self.device = "cpu" if device == "cpu" else "cuda"
            self.remote_loaded = False

    def set_reference(self, path: Path) -> None:
        self.ref_audio = str(path)

    def set_instruction(self, instruction: str) -> None:
        self.instruction = instruction.strip()

    def load(self) -> None:
        with self.lock:
            if self.remote_loaded:
                return
            import httpx

            response = httpx.post(
                f"{self.service_url}/load",
                json={"model_dir": self.model_path, "device": self.device},
                timeout=600,
            )
            response.raise_for_status()
            self.remote_loaded = bool(response.json().get("loaded"))

    def unload(self) -> None:
        with self.lock:
            try:
                import httpx

                with contextlib.suppress(Exception):
                    httpx.post(f"{self.service_url}/unload", timeout=120).raise_for_status()
            finally:
                self.remote_loaded = False

    def synthesize_sync(self, text: str) -> bytes:
        if not self.reference_ready:
            raise RuntimeError("尚未导入参考音频")
        with self.lock:
            if not self.remote_loaded:
                raise RuntimeError("Fun-CosyVoice3 尚未加载")
            import httpx

            response = httpx.post(
                f"{self.service_url}/synthesize",
                json={
                    "text": text,
                    "reference_audio": self.ref_audio,
                    "instruction": self.instruction,
                    "speed": 1.0,
                },
                timeout=600,
            )
            if response.is_error:
                try:
                    detail = str(response.json().get("detail", "")).strip()
                except Exception:
                    detail = ""
                if detail:
                    raise RuntimeError(detail)
            response.raise_for_status()
            return response.content

    async def synthesize(self, text: str) -> bytes:
        return await asyncio.to_thread(self.synthesize_sync, text)


@dataclass
class SentenceBuffer:
    text: str = ""

    def push(self, token: str) -> list[str]:
        self.text += token
        ready: list[str] = []
        while True:
            match = re.search(r"[。！？!?；;\n]", self.text)
            if match and match.end() >= 5:
                ready.append(self.text[: match.end()].strip())
                self.text = self.text[match.end() :]
                continue
            if len(self.text) >= 48:
                split_at = max(self.text.rfind(mark, 0, 48) for mark in "，、,：:")
                if split_at < 12:
                    split_at = 36
                ready.append(self.text[: split_at + 1].strip())
                self.text = self.text[split_at + 1 :]
                continue
            break
        return [item for item in ready if item]

    def flush(self) -> str:
        result = self.text.strip()
        self.text = ""
        return result
