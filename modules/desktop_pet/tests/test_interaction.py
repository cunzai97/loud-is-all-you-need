"""Exercise the GTK mouse bindings without touching the microphone or keyboard."""
from types import SimpleNamespace
from unittest.mock import Mock

import cairo
import pytest

from loud_pet import window as ui


@pytest.fixture
def bubble(monkeypatch):
    if not ui.Gtk.init_check()[0]:
        pytest.skip("requires GTK display")
    monkeypatch.setattr(ui, "time", SimpleNamespace(monotonic=Mock(return_value=10.0)))
    window = ui.PetWindow(ui.PetHooks(on_move=Mock(), on_menu=Mock()))
    window.set_activity("idle")
    try:
        yield window
    finally:
        window.destroy()


def mouse(window, signal, kind, button=1, x=100):
    event = ui.Gdk.Event.new(kind)
    if kind != ui.Gdk.EventType.MOTION_NOTIFY:
        event.button = button
    event.x_root, event.y_root = x, 100
    return window.emit(signal, event)


def click(window):
    assert mouse(window, "button-press-event", ui.Gdk.EventType.BUTTON_PRESS)
    assert mouse(window, "button-release-event", ui.Gdk.EventType.BUTTON_RELEASE)


def test_pet_clicks_react_and_yield_to_recording(bubble):
    pack = Mock(has_look_rows=False)
    pack.meta.name = "测试桌宠"
    pack.frame_count.return_value = 5
    bubble._mode, bubble._pack = "pet", pack
    bubble._update_tooltip()
    assert "连点" in bubble.get_tooltip_text()
    bubble._enter()
    click(bubble)
    assert bubble._active_anim_key(10) == "petting"
    click(bubble)
    assert bubble._active_anim_key(10) == "delighted"
    ui.time.monotonic.return_value = 10.5
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 88, 88)
    bubble._draw(None, cairo.Context(surface))
    assert pack.draw_frame.call_args.args[1] == ui.ROW_WAVING
    assert bubble._active_anim_key(12) == "idle"
    click(bubble)
    for state in ("listening", "processing", "polishing", "saved", "error"):
        bubble.set_activity(state)
        click(bubble)
        assert bubble._active_anim_key(10.5) == state
        assert not bubble._transient_action
    assert not hasattr(bubble, "controller")


def test_drag_and_menu_are_separate_from_click(bubble):
    assert mouse(bubble, "button-press-event", ui.Gdk.EventType.BUTTON_PRESS)
    assert mouse(bubble, "motion-notify-event", ui.Gdk.EventType.MOTION_NOTIFY, x=120)
    assert mouse(bubble, "button-release-event", ui.Gdk.EventType.BUTTON_RELEASE, x=120)
    bubble.hooks.on_move.assert_called_once()
    assert not bubble._transient_action
    assert mouse(bubble, "button-press-event", ui.Gdk.EventType.BUTTON_PRESS, button=3)
    bubble.hooks.on_menu.assert_called_once()
    click(bubble)
    assert bubble._transient_action == "ripple"
    ui.time.monotonic.return_value = 11
    bubble._animate()
    assert not bubble._transient_action
    bubble.set_activity("listening")
    click(bubble)
    assert bubble.state == "listening" and not bubble._transient_action
    assert not hasattr(bubble, "controller")


def test_appearance_changes_do_not_write_position_or_host_settings(bubble):
    from loud_pet.appearance import AppearancePanel

    panel = AppearancePanel({"size": 272, "style": "orb", "pos_x": 44, "pos_y": 52})
    try:
        assert panel.size_spin.get_value_as_int() == 272
        panel.size_spin.set_value(336)
        changes = panel.values()
        assert changes["size"] == 336 and changes["style"] == "orb"
        assert changes.keys() == {"style", "pet_id", "size", "cursor_look", "edge_peek"}
    finally:
        panel.destroy()
