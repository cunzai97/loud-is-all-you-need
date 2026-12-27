"""Integration at the dictation/desktop-pet boundary."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from companion import Bubble, PetHooks
from loud_pet.window import Gtk, Gdk


def test_host_status_and_clicks_are_independent(monkeypatch):
    if not Gtk.init_check()[0]:
        pytest.skip("requires GTK display")
    host = Mock()
    window = Bubble(PetHooks(on_move=host.on_move, on_close=host.on_close,
                             on_menu=host.on_menu, level=lambda: 0.2),
                    hotkey_label=lambda: "Ctrl+O")
    try:
        # Headless Broadway reports a zero-sized monitor until a client connects.
        area = SimpleNamespace(x=0, y=0, width=1280, height=720)
        monkeypatch.setattr(window, "_current_workarea", lambda *args: area)
        window.apply_companion_settings({"style": "orb", "pos_x": 12, "pos_y": 20})
        assert window._anchor_pos == (12, 20)
        window.set_wake_status(True, "小鱼在吗", "好了小鱼")
        for state in ("idle", "listening", "polishing"):
            window.set_state(state)
            assert "好了小鱼" in window.get_tooltip_text()
            if state == "idle":
                assert "Ctrl+O" in window.get_tooltip_text()
            for signal, kind in (("button-press-event", Gdk.EventType.BUTTON_PRESS),
                                 ("button-release-event", Gdk.EventType.BUTTON_RELEASE)):
                event = Gdk.Event.new(kind)
                event.button = 1
                assert window.emit(signal, event)
            assert window.state == state
        assert not host.mock_calls
        window.set_wake_status(False)
        assert "好了小鱼" not in window.get_tooltip_text()
    finally:
        window.destroy()
    host.on_close.assert_called_once_with()
