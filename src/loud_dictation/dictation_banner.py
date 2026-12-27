"""Click-through dictation status banner owned by the dictation application."""
from __future__ import annotations

import math
from typing import Any

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo


class StatusBanner(Gtk.Window):
    """Click-through floating pill near the pointer to show dictation status."""

    def __init__(self, controller: Any) -> None:
        super().__init__(title="Dictation Status")
        self.controller = controller
        self.mode = "listening"
        self.count = 0
        self.preview = ""
        self.phase = 0.0
        self._last_pos: tuple[int, int] = (-1000, -1000)
        self.set_decorated(False)
        self.set_resizable(False)
        self.set_keep_above(True)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)
        self.set_accept_focus(False)
        self.set_app_paintable(True)
        self.set_type_hint(Gdk.WindowTypeHint.NOTIFICATION)
        self.stick()
        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.set_visual(visual)
        self.area = Gtk.DrawingArea()
        self.area.set_size_request(360, 54)
        self.area.connect("draw", self._draw)
        self.add(self.area)
        self.connect("map", self._make_click_through)
        self.hide()
        GLib.timeout_add(50, self._animate)

    def _make_click_through(self, *_args) -> None:
        import cairo

        win = self.get_window()
        if win is not None:
            win.input_shape_combine_region(cairo.Region(), 0, 0)

    def _animate(self) -> bool:
        if self.get_visible():
            self.phase = (self.phase + 0.09) % (math.pi * 2)
            self.area.queue_draw()
        return True

    def show_status(self, mode: str, count: int = 0) -> None:
        self.mode = mode
        self.count = count
        if not self.get_visible():
            self.show_all()
            self._make_click_through()
        else:
            self.area.queue_draw()
        self._place()

    def hide_banner(self) -> None:
        if self.get_visible():
            self.hide()

    def _label_text(self) -> str:
        if self.preview and self.mode in ("listening", "processing", "error", "done", "notice", "preview"):
            return self.preview
        if self.mode == "listening":
            if self.count > 0:
                return f"正在语音输入 · 已发送 {self.count} 段 · 再按 {self.controller.hotkey_label} 结束"
            return f"正在语音输入 · 再按 {self.controller.hotkey_label} 结束"
        if self.mode == "processing":
            return "正在识别剩余片段 · 马上结束…"
        if self.mode == "done":
            if self.count > 0:
                return f"语音输入结束 · 已发送粘贴 {self.count} 段"
            return "语音输入已结束"
        return "语音输入状态异常"

    def _place(self) -> bool:
        display = Gdk.Display.get_default()
        if display is None:
            return False
        seat = display.get_default_seat()
        ptr = seat.get_pointer() if seat else None
        if ptr:
            pos = ptr.get_position()
            px, py = int(pos[-2]), int(pos[-1])
        else:
            px, py = self._last_pos
        monitor = display.get_monitor_at_point(px, py) or display.get_primary_monitor()
        geo = monitor.get_workarea() if monitor else None
        gw, gh = self.get_size()
        gw = gw or 360
        gh = gh or 54
        x, y = px + 20, py + 22
        if geo:
            if x + gw > geo.x + geo.width:
                x = max(geo.x, px - gw - 16)
            if y + gh > geo.y + geo.height:
                y = max(geo.y, py - gh - 16)
            x = max(geo.x, min(x, geo.x + geo.width - gw))
            y = max(geo.y, min(y, geo.y + geo.height - gh))
        self._last_pos = (x, y)
        self.move(int(x), int(y))
        return False

    def _follow(self) -> bool:
        if not self.controller.session_active:
            return False
        display = Gdk.Display.get_default()
        seat = display.get_default_seat() if display else None
        ptr = seat.get_pointer() if seat else None
        if ptr:
            pos = ptr.get_position()
            px, py = int(pos[-2]), int(pos[-1])
            ox, oy = self._last_pos
            if abs(px - (ox - 20)) > 90 or abs(py - (oy - 22)) > 90:
                self._place()
        return True

    def _draw(self, _widget, context) -> bool:
        width, height = self.get_size()
        context.set_operator(1)  # cairo.OPERATOR_SOURCE
        context.set_source_rgba(0, 0, 0, 0)
        context.paint()
        context.set_operator(2)  # cairo.OPERATOR_OVER

        palette = {
            "listening": (1.0, 0.32, 0.28),
            "processing": (0.42, 0.70, 1.0),
            "preview": (0.76, 0.64, 1.0),
            "done": (0.38, 0.90, 0.52),
            "notice": (0.60, 0.73, 0.85),
            "error": (1.0, 0.35, 0.35),
        }
        color = palette.get(self.mode, palette["listening"])

        radius = 16
        x0, y0, w, h = 2, 2, width - 4, height - 4
        context.new_sub_path()
        context.arc(x0 + w - radius, y0 + radius, radius, -math.pi / 2, 0)
        context.arc(x0 + w - radius, y0 + h - radius, radius, 0, math.pi / 2)
        context.arc(x0 + radius, y0 + h - radius, radius, math.pi / 2, math.pi)
        context.arc(x0 + radius, y0 + radius, radius, math.pi, 3 * math.pi / 2)
        context.close_path()
        context.set_source_rgba(0.06, 0.08, 0.12, 0.94)
        context.fill_preserve()
        context.set_line_width(2.6)
        context.set_source_rgba(*color, 0.95)
        context.stroke()

        pulse = (math.sin(self.phase * 2.2) + 1) / 2
        dot_alpha = 0.45 + 0.55 * pulse if self.mode == "listening" else 0.95
        context.arc(24, 22 if self.mode == "preview" else height / 2, 7, 0, math.tau)
        context.set_source_rgba(*color, dot_alpha)
        context.fill()

        layout = PangoCairo.create_layout(context)
        desc = Pango.FontDescription.from_string("Sans Bold 14")
        layout.set_font_description(desc)
        label = self._label_text()
        if self.mode == "preview":
            heading, _, body = label.partition("\n")
            heading_layout = PangoCairo.create_layout(context)
            heading_layout.set_font_description(Pango.FontDescription.from_string("Sans Bold 11"))
            heading_layout.set_text(heading, -1)
            context.move_to(42, 13)
            context.set_source_rgba(*color, 1.0)
            PangoCairo.show_layout(context, heading_layout)
            layout.set_font_description(Pango.FontDescription.from_string("Sans 13"))
            layout.set_width(600 * Pango.SCALE)
            layout.set_wrap(Pango.WrapMode.WORD_CHAR)
            layout.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
            layout.set_height(-9)
            layout.set_spacing(3 * Pango.SCALE)
            label = body.replace("\n", " ")
        layout.set_text(label, -1)
        _ink, logical = layout.get_extents()
        text_w = logical.width / Pango.SCALE
        text_h = logical.height / Pango.SCALE
        context.move_to(42, 40 if self.mode == "preview" else (height - text_h) / 2)
        context.set_source_rgba(1, 1, 1, 0.98)
        PangoCairo.show_layout(context, layout)

        needed_w = int(text_w + 62)
        needed_h = 54
        if self.mode == "preview":
            needed_w = max(needed_w, heading_layout.get_pixel_size()[0] + 68)
            needed_h = int(text_h + 58)
        if abs(width - needed_w) > 4 or abs(height - needed_h) > 4:
            self.area.set_size_request(needed_w, needed_h)
            self.resize(needed_w, needed_h)
            self._place()
        return False
