"""Translate dictation state into visual feedback without sharing the application."""
from typing import Callable

from loud_pet.window import PetHooks, PetWindow
from .pack import pets_dirs


class Bubble(PetWindow):
    TOOLTIPS = {
        "idle": "语音输入已就绪 · 按 Ctrl+Alt 开始说话",
        "saved": "有未自动输入的文稿 · 右键复制",
        "warming": "正在将 ASR 加载到显卡…",
        "listening": "正在聆听 · 停顿自动成段输入 · 再按 Ctrl+Alt 结束 · Esc 取消",
        "processing": "正在识别剩余片段…",
        "polishing": "润色中 · 等待大模型优化文稿…",
        "success": "文字已输入",
        "error": "发生错误 · 右键查看",
    }

    def __init__(self, hooks: PetHooks, hotkey_label: Callable[[], str]) -> None:
        self._hotkey_label = hotkey_label
        super().__init__(hooks, pack_dirs=tuple(pets_dirs()), title="Local Voice Dictation")
        self.set_state("warming")

    def set_state(self, state: str, detail: str = "") -> None:
        text = self.TOOLTIPS.get(state, "").replace("Ctrl+Alt", self._hotkey_label())
        self.set_activity(state, "\n".join(filter(None, (text, detail))))

    def set_wake_status(self, armed: bool, label: str = "", stop_label: str = "") -> None:
        text = f"语音唤醒已开启：{label}" if armed and label else ""
        if text and stop_label:
            text += f" · 结束词：{stop_label}"
        self.set_indicator(armed, text)
