"""GTK desktop pet with an optional compact orb display."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk  # noqa: E402

from .pack import (
    DEFAULT_COMPANION_PREFS,
    ROW_FAILED,
    ROW_IDLE,
    ROW_JUMPING,
    ROW_REVIEW,
    ROW_RUN_LEFT,
    ROW_RUN_RIGHT,
    ROW_RUNNING,
    ROW_WAITING,
    ROW_WAVING,
    PetPack,
    discover_pet_packs,
    load_pet_pack,
    look_direction_frame,
    normalize_companion_prefs,
)

# Mapping from activity -> (spritesheet row, frame duration in seconds)
_PET_ANIM: dict[str, tuple[int, float]] = {
    "idle": (ROW_IDLE, 0.22),
    "saved": (ROW_WAITING, 0.20),
    "warming": (ROW_WAVING, 0.16),
    "listening": (ROW_RUNNING, 0.12),
    "processing": (ROW_REVIEW, 0.16),
    "polishing": (ROW_WAITING, 0.15),
    "success": (ROW_JUMPING, 0.11),
    "error": (ROW_FAILED, 0.15),
    "dragging_right": (ROW_RUN_RIGHT, 0.10),
    "dragging_left": (ROW_RUN_LEFT, 0.10),
    "waving": (ROW_WAVING, 0.13),
    "petting": (ROW_JUMPING, 0.11),
    "delighted": (ROW_WAVING, 0.13),
}


@dataclass(frozen=True)
class PetHooks:
    """The embedding application supplies only the callbacks it wants to handle."""

    on_menu: Callable[[Gdk.EventButton], None] | None = None
    on_move: Callable[[int, int], None] | None = None
    on_close: Callable[[], None] | None = None
    level: Callable[[], float] = lambda: 0.0


class PetWindow(Gtk.Window):
    SIZE = 88

    COLORS = {
        "idle": (0.20, 0.85, 0.76),
        "saved": (1.0, 0.73, 0.18),
        "warming": (0.95, 0.72, 0.28),
        "listening": (1.0, 0.38, 0.30),
        "processing": (0.42, 0.70, 1.0),
        "polishing": (0.72, 0.50, 1.0),
        "success": (0.40, 0.92, 0.55),
        "error": (1.0, 0.30, 0.38),
    }

    def __init__(self, hooks: PetHooks = PetHooks(), *, pack_dirs: tuple[Path, ...] = (),
                 title: str = "Desktop Pet") -> None:
        super().__init__(title=title)
        self.hooks = hooks
        self.pack_dirs = pack_dirs
        self.state = "idle"
        self.phase = 0.0
        self.hovered = False
        self.press_origin: tuple[float, float] | None = None
        self.window_origin: tuple[int, int] | None = None
        self.dragged = False
        self._drag_dir = 0
        self._last_motion_x = 0.0
        self._status_text = ""
        self._cfg = dict(DEFAULT_COMPANION_PREFS)
        self._placed_from_settings = False
        self._mode = "orb"  # active resolved mode: "orb" | "pet"
        self._pack: PetPack | None = None
        self._pack_key: tuple[str, int] | None = None
        self._win_w = self.SIZE
        self._win_h = self.SIZE
        self._frame_idx = 0
        self._last_frame_at = time.monotonic()
        self._transient_action = ""
        self._transient_until = 0.0
        self._look_cell: tuple[int, int] | None = None
        self._last_look_poll = 0.0
        self._dock_side: str | None = None
        self._anchor_pos: tuple[int, int] | None = None
        self._is_tucked = False
        self._indicator = False
        self._indicator_text = ""
        self._last_anim_draw = 0.0

        self.set_default_size(self.SIZE, self.SIZE)
        self.set_resizable(False)
        self.set_decorated(False)
        self.set_keep_above(True)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)
        self.set_accept_focus(False)
        self.set_app_paintable(True)
        self.stick()
        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.set_visual(visual)
        self.area = Gtk.DrawingArea()
        self.area.set_size_request(self.SIZE, self.SIZE)
        self.area.connect("draw", self._draw)
        self.add(self.area)
        self.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
            | Gdk.EventMask.ENTER_NOTIFY_MASK
            | Gdk.EventMask.LEAVE_NOTIFY_MASK
        )
        self.connect("button-press-event", self._press)
        self.connect("button-release-event", self._release)
        self.connect("motion-notify-event", self._motion)
        self.connect("enter-notify-event", self._enter)
        self.connect("leave-notify-event", self._leave)
        self._timer = GLib.timeout_add(40, self._animate)
        self.connect("destroy", self._on_destroy)
        self._place_initially()
        self._update_tooltip()

    def _on_destroy(self, *_args) -> None:
        if self._timer:
            GLib.source_remove(self._timer)
            self._timer = 0
        if self.hooks.on_close:
            self.hooks.on_close()

    @property
    def active_mode(self) -> str:
        return self._mode

    @property
    def active_pet_name(self) -> str:
        return self._pack.meta.name if self._pack is not None else ""

    def set_indicator(self, enabled: bool, text: str = "") -> None:
        if (enabled, text) != (self._indicator, self._indicator_text):
            self._indicator, self._indicator_text = enabled, text
            self._update_tooltip()
            self.area.queue_draw()

    def apply_companion_settings(self, raw_cfg: dict[str, Any] | None) -> None:
        cfg = normalize_companion_prefs(raw_cfg)
        self._cfg = cfg
        prev_mode = self._mode
        prev_size = (self._win_w, self._win_h)
        pack = self._resolve_pack(cfg)
        if pack is not None and cfg["style"] in ("auto", "pet"):
            self._mode = "pet"
            self._pack = pack
            pet_w = cfg["size"]
            pet_h = max(pet_w, int(round(pet_w * pack.meta.cell_height / pack.meta.cell_width)))
            self._win_w = pet_w + 16
            self._win_h = pet_h + 22
        else:
            self._mode = "orb"
            self._pack = None
            self._pack_key = None
            self._win_w = self.SIZE
            self._win_h = self.SIZE
            self._look_cell = None

        if prev_mode != self._mode:
            self._transient_action = ""
        if (self._win_w, self._win_h) != prev_size:
            old_x, old_y = self._anchor_pos or self.get_position()
            old_cx = old_x + prev_size[0] / 2
            old_bottom = old_y + prev_size[1]
            self.area.set_size_request(self._win_w, self._win_h)
            self.resize(self._win_w, self._win_h)
            new_x = int(old_cx - self._win_w / 2)
            new_y = int(old_bottom - self._win_h)
            self._move_clamped(new_x, new_y)
        if not self._placed_from_settings and cfg["pos_x"] is not None and cfg["pos_y"] is not None:
            self._move_clamped(cfg["pos_x"], cfg["pos_y"])
        self._placed_from_settings = True
        self._update_dock_state()
        self._sync_edge_peek()
        self._update_tooltip()
        self.area.queue_draw()

    def _resolve_pack(self, cfg: dict[str, Any]) -> PetPack | None:
        if cfg["style"] == "orb":
            return None
        requested = cfg["pet_id"]
        candidates = discover_pet_packs(self.pack_dirs)
        if not candidates:
            return None
        target = next((c for c in candidates if c.pet_id == requested), candidates[0])
        try:
            mtime_ns = target.spritesheet_path.stat().st_mtime_ns
        except OSError:
            return None
        key = (target.pet_id, mtime_ns)
        if key == self._pack_key and self._pack is not None:
            return self._pack
        try:
            pack = load_pet_pack(target.pet_id, self.pack_dirs)
        except Exception as exc:
            print(f"[companion] 桌宠包加载失败，回退悬浮球：{exc}", flush=True)
            return None
        self._pack_key = key
        return pack

    def poke(self) -> None:
        """React immediately to a tap, with a different response to a second tap."""
        if self.state != "idle":
            return
        now = time.monotonic()
        if self._mode == "orb":
            self._transient_action = "ripple"
            self._transient_until = now + 0.5
        elif self._transient_action == "petting" and now < self._transient_until:
            self._transient_action = "delighted"
            self._transient_until = now + 1.1
        else:
            self._transient_action = "petting"
            self._transient_until = now + 1.1
        self._look_cell = None
        self._frame_idx = 0
        self._last_frame_at = now
        self._sync_edge_peek()
        self.area.queue_draw()

    def _current_workarea(self, x: int | None = None, y: int | None = None):
        display = Gdk.Display.get_default()
        if display is None:
            return None
        monitor = None
        if x is not None and y is not None:
            monitor = display.get_monitor_at_point(x, y)
        if monitor is None:
            monitor = display.get_primary_monitor() or display.get_monitor(0)
        return monitor.get_workarea() if monitor else None

    def _place_initially(self) -> None:
        cfg = self._cfg
        if cfg.get("pos_x") is not None and cfg.get("pos_y") is not None:
            self._move_clamped(cfg["pos_x"], cfg["pos_y"])
            return
        geo = self._current_workarea()
        if geo:
            x = geo.x + geo.width - self._win_w - 28
            y = geo.y + geo.height - self._win_h - 42
            self._anchor_pos = (x, y)
            self.move(x, y)

    def _move_clamped(self, x: int, y: int, *, allow_peek: bool = False) -> None:
        geo = self._current_workarea(x, y)
        if geo and not allow_peek:
            x = max(geo.x, min(x, geo.x + geo.width - self._win_w))
            y = max(geo.y, min(y, geo.y + geo.height - self._win_h))
        if not allow_peek:
            self._anchor_pos = (int(x), int(y))
        self.move(int(x), int(y))

    def _update_dock_state(self) -> None:
        if self._mode != "pet" or not self._cfg.get("edge_peek", True):
            self._dock_side = None
            return
        x, y = self._anchor_pos or self.get_position()
        geo = self._current_workarea(x, y)
        if not geo:
            self._dock_side = None
            return
        if x <= geo.x + 14:
            self._dock_side = "left"
        elif x + self._win_w >= geo.x + geo.width - 14:
            self._dock_side = "right"
        else:
            self._dock_side = None

    def _should_tuck(self) -> bool:
        return (
            self._mode == "pet"
            and self._cfg.get("edge_peek", True)
            and self._dock_side in ("left", "right")
            and self.state == "idle"
            and not self.hovered
            and self.press_origin is None
            and not self._transient_action
        )

    def _sync_edge_peek(self) -> None:
        if self.press_origin is not None:
            return
        tuck = self._should_tuck()
        if self._anchor_pos is None:
            self._anchor_pos = self.get_position()
        ax, ay = self._anchor_pos
        geo = self._current_workarea(ax, ay)
        if tuck and geo:
            offset = int(self._win_w * 0.42)
            target_x = geo.x - offset if self._dock_side == "left" else geo.x + geo.width - self._win_w + offset
            if not self._is_tucked:
                self._is_tucked = True
                self.move(target_x, ay)
        elif self._is_tucked:
            self._is_tucked = False
            self._move_clamped(ax, ay, allow_peek=False)

    def _update_tooltip(self) -> None:
        lines = [self._status_text]
        if self._mode == "pet" and self._pack is not None and self.state == "idle":
            lines[0] = " · ".join(filter(None, (self.active_pet_name, self._status_text)))
            lines.append("左键轻点跳一跳 · 连点挥手送爱心 · 拖拽移动")
        if self._indicator:
            lines.append(self._indicator_text)
        self.set_tooltip_text("\n".join(filter(None, lines)) or None)

    def set_activity(self, state: str, text: str = "") -> None:
        """Display a host activity. Unknown activities fall back to idle."""
        state = state if state in self.COLORS else "idle"
        prev = self.state
        self.state = state
        self._status_text = text
        if state != prev:
            self._frame_idx = 0
            self._last_frame_at = time.monotonic()
            if state != "idle":
                self._look_cell = None
                self._transient_action = ""
        self._update_tooltip()
        self._sync_edge_peek()
        self.area.queue_draw()

    def _active_anim_key(self, now: float) -> str:
        if self.press_origin is not None and self.dragged and self._drag_dir != 0:
            return "dragging_right" if self._drag_dir > 0 else "dragging_left"
        if self._transient_action and now < self._transient_until and self.state == "idle":
            return self._transient_action
        if self._transient_action and now >= self._transient_until:
            self._transient_action = ""
            self._sync_edge_peek()
        return self.state if self.state in _PET_ANIM else "idle"

    def _poll_cursor_look(self, now: float) -> None:
        if (
            self._mode != "pet"
            or self._pack is None
            or not self._pack.has_look_rows
            or not self._cfg.get("cursor_look", True)
            or self.state != "idle"
            or self.hovered
            or self.press_origin is not None
            or self._transient_action
            or self._is_tucked
        ):
            self._look_cell = None
            return
        if now - self._last_look_poll < 0.16:
            return
        self._last_look_poll = now
        display = Gdk.Display.get_default()
        seat = display.get_default_seat() if display else None
        ptr = seat.get_pointer() if seat else None
        if ptr is None:
            return
        pos = ptr.get_position()
        px, py = float(pos[-2]), float(pos[-1])
        wx, wy = self.get_position()
        dx = px - (wx + self._win_w / 2)
        dy = py - (wy + self._win_h / 2)
        dist = math.hypot(dx, dy)
        if 38.0 <= dist <= 1600.0:
            new_cell = look_direction_frame(dx, dy)
            if new_cell != self._look_cell:
                self._look_cell = new_cell
                self.area.queue_draw()
        elif self._look_cell is not None:
            self._look_cell = None
            self.area.queue_draw()

    def _animate(self) -> bool:
        now = time.monotonic()
        self.phase = (self.phase + 0.06) % (math.pi * 2)
        if self._mode == "orb":
            if self._transient_action == "ripple":
                if now >= self._transient_until:
                    self._transient_action = ""
                self.area.queue_draw()
            elif self.state in {"warming", "listening", "processing", "polishing", "success"} or self.hovered:
                self.area.queue_draw()
            return True

        key = self._active_anim_key(now)
        row, frame_dt = _PET_ANIM[key]
        needs_draw = False
        if key == "idle" and self._pack is not None and self._pack.has_look_rows:
            self._poll_cursor_look(now)
        if self._look_cell is None and now - self._last_frame_at >= frame_dt:
            self._last_frame_at = now
            count = self._pack.frame_count(row) if self._pack is not None else 1
            self._frame_idx = (self._frame_idx + 1) % max(1, count)
            needs_draw = True
        if key in {"warming", "listening", "processing", "polishing", "success", "petting", "delighted"} and now - self._last_anim_draw >= 0.04:
            needs_draw = True
        if needs_draw:
            self._last_anim_draw = now
            self.area.queue_draw()
        return True

    def _draw(self, _widget, context) -> bool:
        context.set_operator(1)  # cairo.OPERATOR_SOURCE
        context.set_source_rgba(0, 0, 0, 0)
        context.paint()
        context.set_operator(2)  # cairo.OPERATOR_OVER
        if self._mode == "pet" and self._pack is not None:
            return self._draw_pet(context)
        return self._draw_orb(context)

    def _draw_pet(self, context) -> bool:
        import cairo

        now = time.monotonic()
        w, h = self._win_w, self._win_h
        cx = w / 2
        color = self.COLORS.get(self.state, self.COLORS["idle"])
        pulse = (math.sin(self.phase * 2) + 1) / 2

        # Soft feathered radial shadow / state glow halo beneath the pet.
        halo_rx = w * 0.36
        halo_ry = max(9.0, h * 0.08)
        halo_y = h - max(22, halo_ry)
        context.save()
        context.translate(cx, halo_y)
        context.scale(halo_rx, halo_ry)
        grad = cairo.RadialGradient(0, 0, 0.05, 0, 0, 1.0)
        if self.state in {"listening", "processing", "polishing", "warming", "error", "success"}:
            peak = 0.42 + pulse * 0.20
            grad.add_color_stop_rgba(0.0, *color, peak)
            grad.add_color_stop_rgba(0.55, *color, peak * 0.45)
            grad.add_color_stop_rgba(1.0, *color, 0.0)
        else:
            alpha = 0.30 if self.hovered else 0.20
            grad.add_color_stop_rgba(0.0, 0.01, 0.03, 0.06, alpha)
            grad.add_color_stop_rgba(1.0, 0.01, 0.03, 0.06, 0.0)
        context.set_source(grad)
        context.arc(0, 0, 1.0, 0, math.tau)
        context.fill()
        context.restore()

        # Choose current spritesheet cell.
        key = self._active_anim_key(now)
        if key == "idle" and self._look_cell is not None:
            row, col = self._look_cell
        else:
            row, _ = _PET_ANIM[key]
            col = self._frame_idx % max(1, self._pack.frame_count(row))

        draw_w = w - 16
        draw_h = h - 22
        bounce = 0.0
        if self.state == "listening":
            level = max(0.0, self.hooks.level())
            bounce = -min(6.0, level * 8.0)
        elif key == "petting":
            bounce = -abs(math.sin(self.phase * 4)) * 5.0

        self._pack.draw_frame(context, row, col, 8, 6 + bounce, draw_w, draw_h)

        # Compact live audio equalizer bar strip when listening (scales with pet size).
        if self.state == "listening":
            level = max(0.12, self.hooks.level())
            scale = max(0.9, w / 160.0)
            context.set_line_cap(1)
            context.set_source_rgba(*color, 0.96)
            for idx, factor in enumerate((0.45, 0.80, 1.0, 0.78, 0.45)):
                wobble = 0.72 + 0.28 * math.sin(self.phase * 3 + idx * 0.9)
                bar_h = (3.5 + 11.0 * factor * level * wobble) * scale
                bx = cx + (idx - 2) * (7.0 * scale)
                context.set_line_width(3.2 * scale)
                context.move_to(bx, h - 10 * scale - bar_h / 2)
                context.line_to(bx, h - 10 * scale + bar_h / 2)
                context.stroke()

        # Top-right badge for pending/saved drafts.
        if self.state == "saved":
            bx, by = w - 16, 16
            context.arc(bx, by, 8.5, 0, math.tau)
            context.set_source_rgba(0.08, 0.10, 0.14, 0.9)
            context.fill()
            context.arc(bx, by, 6.5, 0, math.tau)
            context.set_source_rgba(*self.COLORS["saved"], 1.0)
            context.fill()

        # Bottom-right cyan indicator for the host activity.
        if self._indicator and self.state == "idle":
            wx, wy = w - 15, h - 15
            context.arc(wx, wy, 5.6, 0, math.tau)
            context.set_source_rgba(0.05, 0.09, 0.12, 0.88)
            context.fill()
            context.arc(wx, wy, 3.8, 0, math.tau)
            context.set_source_rgba(0.20, 0.92, 0.82, 0.95)
            context.fill()

        # Subtle sparkle ring during petting reaction.
        if key == "petting":
            context.set_source_rgba(0.45, 0.88, 1.0, 0.88)
            for i in range(4):
                ang = self.phase * 2.5 + i * math.pi / 2
                sx = cx + math.cos(ang) * (w * 0.36)
                sy = h * 0.36 + math.sin(ang) * (h * 0.22)
                context.arc(sx, sy, 2.8, 0, math.tau)
                context.fill()
        elif key == "delighted":
            # Stagger two hearts around the face, keeping them inside the window.
            elapsed = 1.1 - (self._transient_until - now)
            for side, delay in ((-1, 0.0), (1, 0.2)):
                t = (elapsed - delay) / 0.9
                if not 0 < t < 1:
                    continue
                context.save()
                context.translate(cx + side * w * (0.29 + 0.09 * t), h * (0.36 - 0.27 * t))
                size = w * 0.055 * min(1, t * 5)
                context.scale(size, size)
                context.move_to(0, 0.9)
                context.curve_to(-2, -0.4, -0.6, -1.5, 0, -0.65)
                context.curve_to(0.6, -1.5, 2, -0.4, 0, 0.9)
                context.set_source_rgba(1, 0.36, 0.55, min(1, (1 - t) * 4))
                context.fill_preserve()
                context.set_source_rgba(1, 0.94, 0.98, min(1, (1 - t) * 4))
                context.set_line_width(0.12)
                context.stroke()
                context.restore()
        return False

    def _draw_orb(self, context) -> bool:
        import cairo

        width = self.SIZE
        center = width / 2
        color = self.COLORS[self.state]

        pulse = (math.sin(self.phase * 2) + 1) / 2
        if self._transient_action == "ripple":
            remaining = max(0, (self._transient_until - time.monotonic()) / 0.5)
            context.arc(center, center, 42 - 12 * remaining, 0, math.tau)
            context.set_source_rgba(*color, 0.8 * remaining)
            context.set_line_width(2)
            context.stroke()
        if self.state in {"listening", "processing", "warming", "polishing"}:
            outer = 33 + pulse * 3
            context.arc(center, center, outer, 0, math.tau)
            context.set_source_rgba(*color, 0.09 + pulse * 0.06)
            context.fill()

        context.arc(center, center + 2, 30, 0, math.tau)
        context.set_source_rgba(0.01, 0.025, 0.035, 0.24)
        context.fill()
        context.arc(center, center, 29, 0, math.tau)
        gradient = cairo.RadialGradient(center - 8, center - 10, 2, center, center, 33)
        gradient.add_color_stop_rgba(0, 0.10, 0.15, 0.17, 0.98)
        gradient.add_color_stop_rgba(0.72, 0.035, 0.065, 0.075, 0.99)
        gradient.add_color_stop_rgba(1, 0.015, 0.03, 0.035, 1)
        context.set_source(gradient)
        context.fill_preserve()
        context.set_line_width(1.4 if not self.hovered else 2.0)
        context.set_source_rgba(*color, 0.74 if self.hovered else 0.48)
        context.stroke()

        context.set_line_cap(1)  # cairo.LINE_CAP_ROUND
        context.set_line_join(1)
        context.set_source_rgba(*color, 0.96)
        if self.state in {"idle", "saved"}:
            context.set_line_width(2.3)
            context.rectangle(center - 5, center - 11, 10, 17)
            context.stroke()
            context.arc(center, center - 2, 10, 0.18, math.pi - 0.18)
            context.stroke()
            context.move_to(center, center + 8)
            context.line_to(center, center + 13)
            context.move_to(center - 5, center + 13)
            context.line_to(center + 5, center + 13)
            context.stroke()
        elif self.state == "listening":
            level = max(0.12, self.hooks.level())
            for index, factor in enumerate((0.45, 0.78, 1.0, 0.72, 0.42)):
                wobble = 0.72 + 0.28 * math.sin(self.phase * 3 + index * 0.9)
                height = 5 + 18 * factor * level * wobble
                x = center + (index - 2) * 6
                context.set_line_width(3.2)
                context.move_to(x, center - height / 2)
                context.line_to(x, center + height / 2)
                context.stroke()
        elif self.state in {"warming", "processing", "polishing"}:
            context.set_line_width(3.0)
            start = self.phase if self.state in {"processing", "polishing"} else -self.phase * 0.65
            context.arc(center, center, 11, start, start + math.pi * 1.35)
            context.stroke()
            dot_x = center + math.cos(start) * 11
            dot_y = center + math.sin(start) * 11
            context.arc(dot_x, dot_y, 2.2, 0, math.tau)
            context.fill()
        elif self.state == "success":
            context.set_line_width(3.2)
            context.move_to(center - 10, center)
            context.line_to(center - 3, center + 7)
            context.line_to(center + 11, center - 8)
            context.stroke()
        else:
            context.set_line_width(3.0)
            context.move_to(center, center - 10)
            context.line_to(center, center + 3)
            context.stroke()
            context.arc(center, center + 10, 1.8, 0, math.tau)
            context.fill()
        if self.state == "saved":
            context.arc(center + 20, center - 20, 7, 0, math.tau)
            context.set_source_rgba(*color, 1)
            context.fill()
        if self._indicator and self.state == "idle":
            context.arc(center + 20, center + 20, 4.5, 0, math.tau)
            context.set_source_rgba(0.20, 0.92, 0.82, 0.95)
            context.fill()
        return False

    def _press(self, _widget, event) -> bool:
        if event.button == 3 and self.hooks.on_menu:
            self.hooks.on_menu(event)
            return True
        if event.button == 2:
            self.poke()
            return True
        if event.button != 1:
            return False
        self.press_origin = (event.x_root, event.y_root)
        self._last_motion_x = event.x_root
        self.window_origin = self.get_position()
        self.dragged = False
        self._drag_dir = 0
        self._look_cell = None
        return True

    def _motion(self, _widget, event) -> bool:
        if not self.press_origin or not self.window_origin:
            return False
        dx = event.x_root - self.press_origin[0]
        dy = event.y_root - self.press_origin[1]
        step_x = event.x_root - self._last_motion_x
        self._last_motion_x = event.x_root
        if abs(dx) + abs(dy) > 5:
            self.dragged = True
            self._is_tucked = False
            if abs(step_x) > 1:
                self._drag_dir = 1 if step_x > 0 else -1
            nx = int(self.window_origin[0] + dx)
            ny = int(self.window_origin[1] + dy)
            self._anchor_pos = (nx, ny)
            self.move(nx, ny)
            if self._mode == "pet":
                self.area.queue_draw()
        return True

    def _release(self, _widget, event) -> bool:
        if event.button != 1 or self.press_origin is None:
            return False
        self.press_origin = None
        self.window_origin = None
        self._drag_dir = 0
        if self.dragged:
            x, y = self.get_position()
            self._move_clamped(x, y, allow_peek=False)
            self._update_dock_state()
            if self.hooks.on_move and self._anchor_pos is not None:
                self.hooks.on_move(*self._anchor_pos)
            self._sync_edge_peek()
            self.area.queue_draw()
        else:
            self.poke()
        return True

    def _enter(self, *_args) -> bool:
        self.hovered = True
        if self._mode == "pet" and self.state == "idle" and not self._transient_action:
            self._transient_action = "waving"
            self._transient_until = time.monotonic() + 0.85
            self._frame_idx = 0
            self._last_frame_at = time.monotonic()
        self._sync_edge_peek()
        self.area.queue_draw()
        return False

    def _leave(self, *_args) -> bool:
        self.hovered = False
        self._sync_edge_peek()
        self.area.queue_draw()
        return False
