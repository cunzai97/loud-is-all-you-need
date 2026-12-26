"""History hotkeys: synthetic X keymaps and isolated GTK; never inject into the desktop."""

from collections import deque
from unittest.mock import Mock
import pytest

from dictation_history_hotkeys import validate, validate_all, Chords

CODES = {
    "Control_L": 37,
    "Control_R": 105,
    "Alt_L": 64,
    "Alt_R": 108,
    "Shift_L": 50,
    "Shift_R": 62,
    "Super_L": 133,
    "Super_R": 134,
    "1": 10,
    "2": 11,
    "3": 12,
    "F6": 72,
    "Esc": 9,
    "Escape": 9,
    "space": 65,
    "c": 54,
    "z": 52,
    "x": 53,
    "v": 55,
    "F8": 74,
    "Return": 36,
    "F4": 70,
}
REC = ({37, 105}, {64, 108})


def resolve(name):
    return CODES.get(name, 0)


def bindings(values):
    return validate(values, resolve, REC, 9)


@pytest.mark.parametrize(
    "invalid",
    [
        ["ctrl+alt+1", "", ""],
        ["ctrl+shift+1", "shift+control+1", ""],
        ["ctrl+shift+esc", "", ""],
        ["ctrl+shift+unknown", "", ""],
        ["ctrl+shift+F7", "", ""],
        ["ctrl+shift++1", "", ""],
        ["ctrl+ctrl+F6", "", ""],
        ["shift", "", ""],
        ["a", "", ""],
        ["ctrl+c", "", ""],
        ["alt+F4", "", ""],
        ["ctrl+shift+1", "ctrl+shift+super+1", ""],
    ],
)
def test_invalid_duplicate_conflicting_and_unresolved(invalid):
    with pytest.raises(ValueError):
        bindings(invalid)


def test_empty_and_supported_chords():
    labels, groups = bindings([" ctrl + shift + 1 ", "Alt+F6", ""])
    assert labels == ("Ctrl+Shift+1", "Alt+F6", "", "")
    assert groups[0] == ({37, 105}, {50, 62}, {10}) and not groups[2]
    assert bindings(["", "", ""])[0] == ("", "", "", "")


def test_long_hold_extra_modifier_latched_release_and_rebind():
    state = Chords()
    a = bindings(["Ctrl+Shift+1", "Ctrl+Shift+2", "Ctrl+Shift+3"])[1]
    state.configure(a)
    c1 = {37, 50, 10}
    c2 = {37, 50, 11}
    assert state.feed(c1) == []  # config changed while keys held
    assert state.feed(set()) == []
    assert state.feed(c1) == [0]
    for _ in range(40):
        assert state.feed(c1) == []
    assert state.feed({37, 50}) == [] and state.feed(c1) == []  # release only primary
    assert state.feed(set()) == []
    assert state.feed(c1 | {133}) == []
    assert state.feed(c1) == []  # releasing extra modifier never fires
    assert state.feed(set()) == []
    assert state.feed(c2) == [1]
    state.configure(bindings(["Ctrl+Shift+2", "Ctrl+Shift+3", "Alt+F6"])[1])
    assert state.feed(c2) == []
    assert state.feed(set()) == []
    assert state.feed(c2) == [0]
    assert state.feed(set()) == []
    assert state.feed({108, 72}) == [2]


def test_integration_existing_poll_loop_with_synthetic_x_keymap(monkeypatch):
    import dictation as app

    listener = app.HotkeyListener(Mock(), "ctrl+alt", Mock())
    history = Mock()
    listener.history_callback = history
    # All X calls here are fake functions. No server connection or XTest input.
    monkeypatch.setattr(app.X11, "XOpenDisplay", lambda _: 1)
    monkeypatch.setattr(app.X11, "XCloseDisplay", lambda _: None)
    monkeypatch.setattr(app.X11, "XStringToKeysym", lambda b: resolve(b.decode()))
    monkeypatch.setattr(app.X11, "XKeysymToKeycode", lambda _d, key: key)
    assert (
        listener.configure_history(["ctrl+shift+1", "ctrl+shift+2", "ctrl+shift+3"])[0]
        == "Ctrl+Shift+1"
    )
    c1 = {37, 50, 10}
    c2 = {37, 50, 11}
    c3 = {105, 62, 12}
    frames = iter(
        [
            set(),
            c1,
            c1,
            set(),
            c2 | {133},
            c2,
            set(),
            c2,
            set(),
            c3,
            set(),
            {37, 64},
            {37, 64},
            set(),
            {9},
        ]
    )

    class Done(Exception):
        pass

    def qkm(_display, keys):
        try:
            down = next(frames)
        except StopIteration:
            raise Done
        for i in range(32):
            keys[i] = 0
        for k in down:
            keys[k >> 3] |= 1 << (k & 7)

    monkeypatch.setattr(app.X11, "XQueryKeymap", qkm)
    # Synchronously drive the GTK-dispatched callback in this simulation.
    monkeypatch.setattr(app.GLib, "idle_add", lambda callback, *args: callback(*args))
    monkeypatch.setattr(app.time, "sleep", lambda _: None)
    with pytest.raises(Done):
        listener._run()
    assert [c.args for c in history.call_args_list] == [(0,), (1,), (2,)]
    listener.callback.assert_called_once()
    listener.cancel.assert_called_once()
    # A queued dispatch from old bindings cannot execute after reconfiguration.
    gen = listener._history_gen
    listener.configure_history(["", "", ""])
    listener._invoke_history(0, gen)
    assert history.call_count == 3


def test_shortcut_copies_right_complete_entry_or_noop_busy_missing(monkeypatch):
    import dictation as a

    app = a.DictationApplication.__new__(a.DictationApplication)
    app.closed = False
    app._settings_open = False
    app._asr_unloading = False
    app._asr_busy = lambda: False
    app._copy_recognized_text = Mock()
    app._set_tooltip_safe = Mock()
    text = ["第一条" * 60, "第二条\n 完整内容", "第三条", "最新一条\n末尾"]
    app._recent_sessions = deque(
        [a.Session(None, recognized=[x[:20], x[20:]]) for x in text], maxlen=4
    )
    for i, x in enumerate(reversed(text)):
        app._copy_history_shortcut(i)
        app._copy_recognized_text.assert_called_with(x)
    app._asr_busy = lambda: True
    app._copy_history_shortcut(0)
    assert app._copy_recognized_text.call_count == 4
    app._asr_busy = lambda: False
    app._recent_sessions.clear()
    app._copy_history_shortcut(2)
    assert app._copy_recognized_text.call_count == 4
    app._set_tooltip_safe.assert_called_with("还没有对应的历史文字")


def test_real_gtk_settings_validation_empty_and_hot_apply_preserve_prefs(
    tmp_path, monkeypatch
):
    import dictation as a
    from dictation_settings import SettingsDialog

    if not a.Gtk.init_check()[0]:
        pytest.skip("requires isolated GTK Broadway display")
    prefs = a.PrefsStore(tmp_path / "prefs.json")
    prefs.update_settings(
        {
            "llm_polish": {"wait_ms": 5000, "models": [{"custom": "secret-synthetic"}]},
            "recording": {
                "silence_ms": 1200,
                "drain_ms": 450,
                "asr_idle_seconds": 60,
                "asr_device": "auto",
            },
        }
    )
    listener = a.HotkeyListener(Mock(), "ctrl+alt")
    monkeypatch.setattr(
        listener,
        "validate_all",
        lambda record, values: validate_all(record, values, resolve, 9),
    )
    app = a.DictationApplication.__new__(a.DictationApplication)
    app._asr_busy = lambda: False
    app._asr_unloading = False
    app._settings_open = False
    app.bubble = None
    app.learner = None
    app.corpus = None
    app.prefs = prefs
    app.hotkey = listener
    app._recording_defaults = dict(
        silence_ms=1200, drain_ms=450, asr_idle_seconds=60, asr_device="auto"
    )
    app._apply_recording_settings = Mock()
    original = prefs.get()
    rounds = []

    def simulate(dialog):
        i = len(rounds)
        rounds.append(i)
        if i == 0:
            assert [e.get_text() for e in dialog.history_entries] == ["", "", "", ""]
            dialog.history_entries[0].set_text("Ctrl+Alt+1")  # conflict
        elif i == 1:
            assert "冲突" in dialog.status.get_text()
            assert "history_hotkeys" not in prefs.get()
            dialog.record_key.set_text("Ctrl+Shift+F8")
            for e, k in zip(
                dialog.history_entries, ["Alt+Z", "Alt+X", "Alt+C", "Alt+V"]
            ):
                e.set_text(k)
        elif i == 2:
            assert listener.history_labels == ("Alt+Z", "Alt+X", "Alt+C", "Alt+V")
            assert listener.record_label == "Ctrl+Shift+F8"
            dialog.record_key.set_text("Ctrl+Alt")
            for entry in dialog.history_entries:
                entry.set_text("")
        else:
            raise AssertionError("settings did not save")
        return a.Gtk.ResponseType.OK

    monkeypatch.setattr(SettingsDialog, "run", simulate)
    app._show_settings()
    assert prefs.get()["history_hotkeys"] == ["Alt+Z", "Alt+X", "Alt+C", "Alt+V"]
    assert prefs.get()["record_hotkey"] == "Ctrl+Shift+F8"
    assert listener.history_labels == tuple(prefs.get()["history_hotkeys"])
    assert listener.record_label == "Ctrl+Shift+F8"
    assert {
        k: v
        for k, v in prefs.get().items()
        if k not in ("history_hotkeys", "record_hotkey")
    } == original
    app._show_settings()
    assert listener.history_labels == ("", "", "", "")
    assert prefs.get()["history_hotkeys"] == ["", "", "", ""]
    assert listener.record_label == "Ctrl+Alt"
    assert not app._settings_open


def test_four_alt_keys_and_record_modifier_prefix_safety():
    cfg = validate_all("Ctrl+Alt", ["Alt+Z", "Alt+X", "Alt+C", "Alt+V"], resolve, 9)
    label, record, release, labels, history = cfg
    assert (
        label == "Ctrl+Alt"
        and release
        and labels == ("Alt+Z", "Alt+X", "Alt+C", "Alt+V")
    )
    state = Chords()
    state.configure((record, *history), (0,))
    assert state.feed(set()) == []
    for index, key in enumerate((52, 53, 54, 55), 1):
        assert state.feed({64, key}) == [index]
        assert state.feed({64, key}) == []
        assert state.feed(set()) == []
    assert state.feed({37, 64}) == []  # pure modifiers: release-confirmed
    assert state.feed({37, 64, 52}) == []  # extra letter invalidates BOTH actions
    assert state.feed({37, 64}) == []
    assert state.feed(set()) == []
    assert state.feed({37, 64}) == []
    assert state.feed({37}) == []
    assert state.feed(set()) == [0]
    assert state.feed({37, 64}) == []
    assert state.feed(set()) == [0]  # second toggle
    with pytest.raises(ValueError):
        validate_all("Alt+Z", ["Alt+Z", "", "", ""], resolve, 9)
    for r in ("Ctrl", "Ctrl+Unknown", "Ctrl+Esc", ""):
        with pytest.raises(ValueError):
            validate_all(r, ["", "", "", ""], resolve, 9)


def test_actual_poll_loop_hotrebind_and_cli_override(monkeypatch):
    import dictation as a

    listener = a.HotkeyListener(Mock(), "Ctrl+Alt", Mock(), locked=True)
    monkeypatch.setattr(a.X11, "XOpenDisplay", lambda _: 1)
    monkeypatch.setattr(a.X11, "XCloseDisplay", lambda _: None)
    monkeypatch.setattr(a.X11, "XStringToKeysym", lambda b: resolve(b.decode()))
    monkeypatch.setattr(a.X11, "XKeysymToKeycode", lambda _d, k: k)
    assert (
        listener.configure("Ctrl+Shift+F8", ["Alt+Z", "Alt+X", "Alt+C", "Alt+V"])[0]
        == "Ctrl+Alt"
    )
    gen = listener._history_gen
    listener.configure("Ctrl+Alt", ["", "", "", ""])
    listener._invoke_record(gen)
    listener.callback.assert_not_called()
