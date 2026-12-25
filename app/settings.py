from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .config_store import app_data_dir


ROOT_DIR = Path(__file__).resolve().parent.parent
VOICE_DATA_DIR = app_data_dir() / "voice-clone"


@dataclass(frozen=True)
class Settings:
    llm_url: str = os.getenv("LLM_URL", "https://api.openai.com/v1")
    asr_model: str = os.getenv(
        "ASR_MODEL",
        str(app_data_dir() / "models" / "Qwen3-ASR-0.6B-hf"),
    )
    asr_service_url: str = os.getenv("ASR_SERVICE_URL", "").strip()
    tts_model: str = os.getenv(
        "TTS_MODEL",
        str(app_data_dir() / "models" / "Qwen3-TTS-12Hz-1.7B-Base"),
    )
    tts_device: str = os.getenv("TTS_DEVICE", "cuda:0")
    tts_dtype: str = os.getenv("TTS_DTYPE", "float16")
    tts_ref_audio: str = os.getenv("TTS_REF_AUDIO", "").strip()
    tts_ref_text: str = os.getenv("TTS_REF_TEXT", "").strip()
    tts_x_vector_only: bool = os.getenv("TTS_X_VECTOR_ONLY", "false").lower() in {
        "1",
        "true",
        "yes",
    }
    index_tts_service_url: str = os.getenv(
        "INDEX_TTS_SERVICE_URL", "http://127.0.0.1:8767"
    ).rstrip("/")
    cosy_tts_service_url: str = os.getenv(
        "COSY_TTS_SERVICE_URL", "http://127.0.0.1:8768"
    ).rstrip("/")
    voice_data_dir: Path = VOICE_DATA_DIR
    voice_upload_max_mb: int = int(os.getenv("VOICE_UPLOAD_MAX_MB", "25"))
    asr_idle_timeout_seconds: int = int(os.getenv("ASR_IDLE_TIMEOUT_SECONDS", "1800"))
    asr_max_audio_seconds: int = int(os.getenv("ASR_MAX_AUDIO_SECONDS", "30"))
    static_dir: Path = ROOT_DIR / "static"


settings = Settings()
