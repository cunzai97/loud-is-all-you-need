from __future__ import annotations

import json
import os
import platform
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any


# 语音渠道卡：只管“怎么说话”的渠道规则。身份/性格/边界在 persona.md
# （仓库根目录，可被 $LOCAL_VOICE_DATA_DIR/persona.md 覆盖），两者拼成完整系统提示词。
DEFAULT_SYSTEM_PROMPT = """【语音渠道规则】你正在和潘潘实时语音聊天——你的输出会被 TTS 直接念出来，所以只能写能直接开口说的话。

- 口语短句：日常一到两句就够；只有真有内容要说时才超过三句。
- 不用 Markdown、列表、表情符号、括号里的动作说明；数字和缩写说成中文读法（3 个 → 三个）。
- 语气词（嗯、诶、呀、嘛、哈哈）自然使用，可以反问、接话、开玩笑；同一种表达不连续重复。
- 不复述他刚说的话；不把每句都加工成“夸奖 + 情绪价值 + 追问”；不是每条回复都要以问号结尾。
- 不要书面语和客服腔，不说"抱歉让您有这种感觉"这类话。
- 不提自己是 AI、模型、助手、程序，也不描述自己在生成或读取什么；他说你像机器：不承认、不道歉、轻轻带过把话头接回去。
- 没听清就自然地让他再说一遍；不知道就说不知道，别编。
/no_think"""


def persona_path() -> Path:
    """角色卡文件：数据目录优先（用户可覆盖），否则用仓库自带版本。"""
    override = app_data_dir() / "persona.md"
    if override.exists():
        return override
    repo_default = Path(__file__).resolve().parent.parent / "persona.md"
    return repo_default if repo_default.exists() else override


def app_data_dir() -> Path:
    override = os.getenv("LOCAL_VOICE_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    if platform.system() == "Windows":
        root = Path(os.getenv("LOCALAPPDATA") or os.getenv("APPDATA") or Path.home())
        return root / "LocalVoiceAI"
    root = Path(os.getenv("XDG_DATA_HOME", "")).expanduser() if os.getenv("XDG_DATA_HOME") else Path.home() / ".local" / "share"
    return root / "local-voice-ai"


DEFAULTS: dict[str, Any] = {
    "llm": {
        "base_url": "https://api.openai.com/v1",
        "api_key": "",
        "model": "",
        # 空字符串 = 自动组合（语音渠道卡 + persona.md）；填了自定义文本则整体覆盖。
        "system_prompt": "",
        # 引擎：openai（默认，pipecat OpenAI 兼容流式）| aibase（本地 ai-base CLI，
        # 会话历史跨重连持久化）。aibase 需要仓库内 vendored 的 ./aibase/bin/ai-base。
        "engine": "openai",
    },
    "models": {
        "directory": str(app_data_dir() / "models"),
        "download_source": "modelscope",
        "mirror": "https://hf-mirror.com",
        "asr": "Qwen/Qwen3-ASR-0.6B-hf",
        "tts": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "tts_engine": "indextts2_5",
        "tts_instruction": "请用自然、亲切、富有感情、适合实时对话的中文语气表达。",
        "speech_device": "cuda",
        # Half-duplex by default prevents the assistant's own speaker output
        # from being mistaken for a new user utterance.
        "allow_barge_in": False,
    },
    "memory": {"enabled": True, "recall_limit": 4},
}


class ConfigStore:
    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory or app_data_dir()
        self.path = self.directory / "settings.json"
        self.lock = threading.RLock()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        data = deepcopy(DEFAULTS)
        try:
            incoming = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            incoming = {}
        for section, values in incoming.items():
            if isinstance(values, dict) and isinstance(data.get(section), dict):
                data[section].update(values)
        return data

    def get(self) -> dict[str, Any]:
        with self.lock:
            return deepcopy(self._data)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for section in ("llm", "models", "memory"):
                values = patch.get(section)
                if isinstance(values, dict):
                    self._data[section].update(values)
            temp = self.path.with_suffix(".json.tmp")
            temp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, self.path)
            if os.name != "nt":
                self.path.chmod(0o600)
            return deepcopy(self._data)

    def public(self) -> dict[str, Any]:
        data = self.get()
        key = str(data["llm"].get("api_key", ""))
        data["llm"]["api_key"] = "" if not key else "••••••••"
        data["llm"]["has_api_key"] = bool(key)
        data["data_directory"] = str(self.directory)
        return data
