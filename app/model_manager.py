from __future__ import annotations

import asyncio
import os
from pathlib import Path


MODEL_CATALOG = {
    "asr-qwen3-0.6b": {
        "kind": "asr",
        "name": "Qwen3-ASR 0.6B HF",
        "repo_id": "Qwen/Qwen3-ASR-0.6B-hf",
        "size_gb": 1.58,
        "source": "modelscope",
    },
    "tts-qwen3-1.7b-base": {
        "kind": "tts",
        "name": "Qwen3-TTS 1.7B Base / Voice Clone",
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "size_gb": 4.55,
        "source": "modelscope",
    },
    "tts-indextts-2.5": {
        "kind": "tts",
        "name": "IndexTTS-2.5 / Voice Clone",
        "repo_id": "IndexTeam/IndexTTS-2.5",
        "size_gb": 5.49,
        "source": "modelscope",
        "installed_file": "config.yaml",
        "installed_files": [
            "config.yaml",
            "gpt.pth",
            "s2mel.pth",
            "codec.pth",
            "qwen0.6bemo4-merge/config.json",
            "qwen0.6bemo4-merge/model.safetensors",
            "qwen0.6bemo4-merge/tokenizer.json",
        ],
    },
    "tts-cosyvoice3-0.5b": {
        "kind": "tts",
        "name": "Fun-CosyVoice3 0.5B / Streaming Voice Clone",
        "repo_id": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        "size_gb": 5.1,
        "source": "modelscope",
        "installed_files": [
            "cosyvoice3.yaml",
            "llm.pt",
            "flow.pt",
            "hift.pt",
            "campplus.onnx",
            "speech_tokenizer_v3.onnx",
            "CosyVoice-BlankEN/model.safetensors",
        ],
        # The upstream snapshot also contains duplicate RL, TensorRT and batch
        # assets. They are not needed by the standard single-user worker.
        "allow_patterns": [
            "CosyVoice-BlankEN/*",
            "campplus.onnx",
            "config.json",
            "configuration.json",
            "cosyvoice3.yaml",
            "flow.pt",
            "hift.pt",
            "llm.pt",
            "speech_tokenizer_v3.onnx",
        ],
    },
}


class ModelManager:
    def __init__(self) -> None:
        self.tasks: dict[str, dict] = {}

    @staticmethod
    def path_for(item: dict, model_dir: str) -> Path:
        return Path(model_dir).expanduser() / item["repo_id"].split("/")[-1]

    def list(self, model_dir: str) -> list[dict]:
        result = []
        for model_id, item in MODEL_CATALOG.items():
            path = self.path_for(item, model_dir)
            state = self.tasks.get(model_id, {})
            required = item.get("installed_files", [item.get("installed_file", "config.json")])
            result.append({
                "id": model_id,
                **item,
                "path": str(path),
                "installed": all((path / name).is_file() for name in required),
                "status": state.get("status", "idle"),
                "error": state.get("error"),
            })
        return result

    async def download(
        self,
        model_id: str,
        model_dir: str,
        source: str = "modelscope",
        endpoint: str = "",
    ) -> None:
        if model_id not in MODEL_CATALOG:
            raise ValueError("未知模型")
        if self.tasks.get(model_id, {}).get("status") == "downloading":
            return
        self.tasks[model_id] = {"status": "downloading", "error": None}
        item = MODEL_CATALOG[model_id]
        target = self.path_for(item, model_dir)

        def run() -> None:
            if source == "modelscope":
                from modelscope.hub.snapshot_download import snapshot_download as modelscope_download

                target.mkdir(parents=True, exist_ok=True)
                modelscope_download(
                    item["repo_id"],
                    local_dir=str(target),
                    allow_file_pattern=item.get("allow_patterns"),
                )
                return
            from huggingface_hub import snapshot_download

            target.mkdir(parents=True, exist_ok=True)
            previous = os.environ.get("HF_HUB_DISABLE_XET")
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            try:
                snapshot_download(
                    item["repo_id"],
                    local_dir=target,
                    endpoint=endpoint or None,
                    allow_patterns=item.get("allow_patterns"),
                )
            finally:
                if previous is None:
                    os.environ.pop("HF_HUB_DISABLE_XET", None)
                else:
                    os.environ["HF_HUB_DISABLE_XET"] = previous

        try:
            await asyncio.to_thread(run)
            self.tasks[model_id] = {"status": "ready", "error": None}
        except Exception as exc:
            self.tasks[model_id] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
