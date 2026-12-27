from __future__ import annotations
from collections import deque
from types import SimpleNamespace as NS
import queue
import unicodedata as ud
from unittest.mock import Mock
import pytest
from dictation_menu_preview import preview


@pytest.mark.parametrize(
    "text", ["很短的一句话", "Testchip", "abc def", "中英 Mix 123", "é/cafe\u0301"]
)
def test_short_unchanged(text):
    assert preview(text) == text


def test_long_cjk_mixed_and_injection_characters():
    full = "开始确认测试" + ("Testchip和标准单元abcd" * 30) + "结尾签核"
    result = preview(full)
    assert (
        result.startswith("开始确认测试")
        and result.endswith("结尾签核")
        and result.count("…") == 1
    )
    assert (
        sum(
            0
            if ud.category(c).startswith("M")
            else 2
            if ud.east_asian_width(c) in ("W", "F", "A")
            else 1
            for c in result
        )
        <= 60
    )
    assert preview("甲\r\n\t乙\u202e丙\x1b丁") == "甲 乙 丙 丁"
    assert preview("\r\n\x00") == "空白"
    assert preview("a" * 100 + "e\u0301" + "Z" * 2).endswith("e\u0301ZZ")


def test_actual_gtk_four_history_entries_snapshot_and_complete_clipboard(monkeypatch):
    import dictation as app

    if not app.Gtk.init_check()[0]:
        pytest.skip("needs isolated GTK display")
    a = app.DictationApplication.__new__(app.DictationApplication)
    a.asr = NS(device="cuda", process=None)
    a.asr_ready = False
    a._asr_unloading = False
    a._asr_warming = False
    a.asr_idle_seconds = 60
    a.hotkey_label = "Ctrl+Alt"
    a.silence_ms = 1200
    a.last_text = ""
    a.pending_text = ""
    a._recovered_text = ""
    a._asr_busy = lambda: False
    a._prune_failed_audio = lambda: ()
    a.session_active = False
    a._pending_stop_active = False
    a.segments = queue.Queue()
    a.prefs = NS(get=lambda: {"llm_polish": {"enabled": False}})
    a._restore_clipboards = Mock()
    a._set_tooltip_safe = Mock()
    # Same text prefix and suffix: each full entry still belongs to its menu item.
    values = [
        "相同开头" + "甲" * 70 + "相同结尾",
        "相同开头" + "乙" * 70 + "相同结尾",
        "相同开头" + "丙" * 70 + "相同结尾",
        "相同开头" + "丁" * 70 + "相同结尾",
    ]
    records = [app.Session(None, recognized=[v[:20], v[20:]]) for v in values]
    a.session = records[-1]
    a.session.uncertain_delivery = True
    a.session.unsent_parts = [values[-1][20:]]
    a._recent_sessions = deque(records, maxlen=4)
    shown = []
    monkeypatch.setattr(
        app.Gtk.Menu, "popup_at_pointer", lambda m, _event: shown.append(m)
    )
    a.show_menu(None)
    menu = shown[-1]
    copies = [
        x
        for x in menu.get_children()
        if hasattr(x, "get_label") and "优化文字" in (x.get_label() or "")
    ]
    assert len(copies) == 4
    assert [x.get_label().split("（")[0] for x in copies] == [
        "复制上次优化文字",
        "复制上上次优化文字",
        "复制上上上次优化文字",
        "复制上上上上次优化文字",
    ]
    assert all(
        x.get_label().endswith("相同结尾）") and "…" in x.get_label() for x in copies
    )
    pending = [x for x in menu.get_children() if hasattr(x, "get_label")
               and "复制上次待送达部分" in (x.get_label() or "")]
    assert len(pending) == 1
    # Change the live session and underlying text after showing the menu.
    records[0].recognized.append("不能复制后来新增的内容")
    a._recent_sessions.clear()
    clip = Mock()

    monkeypatch.setattr(app.Gtk.Clipboard, "get", lambda *_: clip)
    for x, v in zip(copies, reversed(values)):
        x.activate()
        clip.set_text.assert_called_with(v, -1)
        clip.store.assert_called()
    pending[0].activate()
    clip.set_text.assert_called_with(values[-1][20:], -1)
    menu.destroy()


@pytest.mark.parametrize("width", [208, 224])
def test_pet_size_menu_exact_selection_and_activation(monkeypatch, width):
    import dictation as app

    gtk = Mock()
    items = {}
    def check_item(label):
        item = Mock()
        items[label] = item
        return item
    gtk.CheckMenuItem.side_effect = check_item
    monkeypatch.setattr(app, "Gtk", gtk)
    a = app.DictationApplication.__new__(app.DictationApplication)
    a.asr = NS(device="cpu", process=None)
    a.asr_ready = a._asr_unloading = a._asr_warming = False
    a.session_active = a._pending_stop_active = False
    a.asr_idle_seconds = 60
    a.hotkey_label = "Ctrl+O"
    a.silence_ms = 1200
    a.last_text = a.pending_text = a._recovered_text = ""
    a._recent_sessions = ()
    a._asr_busy = lambda: False
    a._prune_failed_audio = lambda: ()
    a.segments = queue.Queue()
    a.session = app.Session(None)
    a.bubble = Mock(active_mode="pet")
    a.prefs = Mock()
    saved = {"companion": {"size": width}}
    a.prefs.get.return_value = saved
    a.prefs.update_settings.side_effect = saved.update
    a.show_menu(None)
    a.prefs.update_settings.assert_not_called()
    items["中（208 px）"].set_active.assert_called_once_with(width == 208)
    item = items["大（272 px）"]
    signal, callback = item.connect.call_args.args
    assert signal == "activate"
    callback(item)
    a.prefs.update_settings.assert_called_once_with({"companion": {"size": 272}})
    a.bubble.apply_companion_settings.assert_called_once_with({"size": 272})
