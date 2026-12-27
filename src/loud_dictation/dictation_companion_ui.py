"""GTK3 settings page for desktop pet appearance and local Chinese wake/stop phrases."""
from __future__ import annotations

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import Gtk

from companion import AppearancePanel
from companion.pack import pets_dirs
from wake_word import (
    build_keywords_text,
    kws_runtime_status,
    load_valid_tokens,
    normalize_wake_settings,
    resolve_kws_model,
)


class CompanionPage(Gtk.ScrolledWindow):
    def __init__(self, prefs: dict) -> None:
        super().__init__()
        self.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        grid = Gtk.Grid(column_spacing=16, row_spacing=10, margin=12)
        self.add(grid)

        wake = normalize_wake_settings(prefs.get("wake_word"))

        def row(n: int, title: str, widget: Gtk.Widget) -> None:
            grid.attach(Gtk.Label(label=title, xalign=0), 0, n, 1, 1)
            grid.attach(widget, 1, n, 1, 1)
            widget.set_hexpand(True)

        def note(n: int, text: str) -> None:
            grid.attach(Gtk.Label(label=text, xalign=0, wrap=True), 0, n, 2, 1)

        def spin(value: float, lo: float, hi: float, step: float, digits: int = 0) -> Gtk.SpinButton:
            w = Gtk.SpinButton.new_with_range(lo, hi, step)
            w.set_digits(digits)
            w.set_value(value)
            w.set_numeric(True)
            return w

        self.appearance = AppearancePanel(prefs.get("companion"), pack_dirs=tuple(pets_dirs()))
        grid.attach(self.appearance, 0, 0, 2, 1)
        grid.attach(Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL), 0, 6, 2, 1)

        self.wake_enabled = Gtk.CheckButton(label="启用本地语音唤醒与结束词（纯 CPU，不占显存、不花 Token）")
        self.wake_enabled.set_active(wake["enabled"])
        grid.attach(self.wake_enabled, 0, 7, 2, 1)

        ok, status_text = kws_runtime_status(wake["model_dir"])
        note(8, f"唤醒引擎状态：{status_text}" + ("" if ok else "（启用前需先补齐依赖或模型）"))

        self.phrases_view = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.phrases_view.get_buffer().set_text("\n".join(wake["phrases"]))
        phrases_scroll = Gtk.ScrolledWindow()
        phrases_scroll.set_min_content_height(52)
        phrases_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        phrases_scroll.add(self.phrases_view)
        row(9, "唤醒词（每行一个汉字短语）", phrases_scroll)

        self.stop_phrases_view = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.stop_phrases_view.get_buffer().set_text("\n".join(wake["stop_phrases"]))
        stop_scroll = Gtk.ScrolledWindow()
        stop_scroll.set_min_content_height(52)
        stop_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        stop_scroll.add(self.stop_phrases_view)
        row(10, "结束提示词（留空仅靠静默或快捷键）", stop_scroll)

        self.threshold_spin = spin(wake["threshold"], 0.05, 0.85, 0.05, digits=2)
        row(11, "唤醒词阈值（越小越灵敏）", self.threshold_spin)
        self.stop_threshold_spin = spin(wake["stop_threshold"], 0.05, 0.85, 0.05, digits=2)
        row(12, "结束词阈值（越小越灵敏）", self.stop_threshold_spin)

        self.silence_spin = spin(wake["silence_stop_ms"] / 1000.0, 2, 120, 5)
        row(13, "唤醒后静默自动结束（秒）", self.silence_spin)

        self.timeout_spin = spin(wake["no_speech_timeout_ms"] / 1000.0, 3, 120, 5)
        row(14, "唤醒后无人说话超时（秒）", self.timeout_spin)

        self.wake_sound = Gtk.CheckButton(label="唤醒时播放轻微提示音（start.wav）")
        self.wake_sound.set_active(wake["play_sound"])
        grid.attach(self.wake_sound, 0, 15, 2, 1)

        self.auto_enter = Gtk.CheckButton(label="说结束词后，粘贴大模型润色稿并自动按回车")
        self.auto_enter.set_active(wake["auto_enter"])
        grid.attach(self.auto_enter, 0, 16, 2, 1)
        note(17, "回车可能直接发送消息或执行命令。仅语音唤醒并说结束词时生效。整段模式会等润色完成再粘贴一次。润色失败、焦点改变、手动录音或静默结束时不回车。")
        note(18, "说出唤醒词后开始听写，说结束词（如“好了小鱼”）或静默到设定秒数结束。仍可按录音键手动结束或按 Esc 取消。")

        self._initial_model_dir = wake["model_dir"]
        self._initial_score = wake["score"]
        self._has_stop_threshold = isinstance(prefs.get("wake_word"), dict) and "stop_threshold" in prefs["wake_word"]

    def values(self) -> tuple[dict, dict]:
        wbuf = self.phrases_view.get_buffer()
        wake_lines = [line.strip() for line in wbuf.get_text(wbuf.get_start_iter(), wbuf.get_end_iter(), True).splitlines() if line.strip()]
        sbuf = self.stop_phrases_view.get_buffer()
        stop_lines = [line.strip() for line in sbuf.get_text(sbuf.get_start_iter(), sbuf.get_end_iter(), True).splitlines() if line.strip()]
        wake = normalize_wake_settings(
            {
                "enabled": self.wake_enabled.get_active(),
                "phrases": wake_lines,
                "stop_phrases": stop_lines,
                "threshold": self.threshold_spin.get_value(),
                "stop_threshold": self.stop_threshold_spin.get_value(),
                "score": self._initial_score,
                "silence_stop_ms": self.silence_spin.get_value_as_int() * 1000,
                "no_speech_timeout_ms": self.timeout_spin.get_value_as_int() * 1000,
                "play_sound": self.wake_sound.get_active(),
                "auto_enter": self.auto_enter.get_active(),
                "model_dir": self._initial_model_dir,
            },
            reject_overlap=True,
        )
        # Opening settings to edit unrelated options must not migrate a
        # legacy configuration or turn its implicit threshold into an override.
        if not self._has_stop_threshold:
            implicit = normalize_wake_settings({k: v for k, v in wake.items() if k != "stop_threshold"})
            if implicit["stop_threshold"] == wake["stop_threshold"]:
                wake.pop("stop_threshold")
        if wake["enabled"]:
            model = resolve_kws_model(wake["model_dir"])
            if model is None:
                raise ValueError("未找到中文 KWS 模型，无法启用语音唤醒")
            valid_tokens = load_valid_tokens(model.tokens)
            build_keywords_text(
                wake["phrases"],
                valid_tokens,
                stop_phrases=wake["stop_phrases"],
                score=wake["score"],
                threshold=wake["threshold"],
            )
        return self.appearance.values(), wake
