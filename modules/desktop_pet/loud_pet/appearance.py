"""Embeddable appearance controls. The host owns storage and save/cancel."""
from pathlib import Path

from .pack import discover_pet_packs, normalize_companion_prefs, pets_dirs
from .window import Gtk


class AppearancePanel(Gtk.Grid):
    def __init__(self, settings: dict | None, *, pack_dirs: tuple[Path, ...] = ()) -> None:
        super().__init__(column_spacing=16, row_spacing=10)
        comp = normalize_companion_prefs(settings)

        def row(n: int, title: str, widget: Gtk.Widget) -> None:
            self.attach(Gtk.Label(label=title, xalign=0), 0, n, 1, 1)
            self.attach(widget, 1, n, 1, 1)
            widget.set_hexpand(True)

        def note(n: int, text: str) -> None:
            self.attach(Gtk.Label(label=text, xalign=0, wrap=True), 0, n, 2, 1)

        self.style_combo = Gtk.ComboBoxText()
        for key, label in (
            ("auto", "自动（有桌宠包时用桌宠）"),
            ("pet", "桌宠模式"),
            ("orb", "经典悬浮球"),
        ):
            self.style_combo.append(key, label)
        self.style_combo.set_active_id(comp["style"])
        row(0, "外观形态", self.style_combo)

        self.pet_combo = Gtk.ComboBoxText()
        packs = discover_pet_packs(pack_dirs)
        if packs:
            for meta in packs:
                tag = "v2·视线跟随" if meta.has_look_rows else "v1"
                self.pet_combo.append(meta.pet_id, f"{meta.name}（{meta.pet_id} · {tag}）")
            if self.pet_combo.set_active_id(comp["pet_id"]) is False:
                self.pet_combo.set_active(0)
        else:
            self.pet_combo.append(comp["pet_id"], "未发现桌宠包（回退悬浮球）")
            self.pet_combo.set_active(0)
            self.pet_combo.set_sensitive(False)
        row(1, "已安装桌宠", self.pet_combo)

        self.size_spin = Gtk.SpinButton.new_with_range(96, 480, 16)
        self.size_spin.set_value(comp["size"])
        self.size_spin.set_numeric(True)
        row(2, "桌宠宽度（像素，96–480）", self.size_spin)

        self.edge_peek = Gtk.CheckButton(label="靠屏幕左右边缘且闲置时半隐藏（悬停或活动时自动弹出）")
        self.edge_peek.set_active(comp["edge_peek"])
        self.attach(self.edge_peek, 0, 3, 2, 1)

        self.cursor_look = Gtk.CheckButton(label="闲置时视线跟随鼠标（需 v2 图集，如蓝色大肥鱼）")
        self.cursor_look.set_active(comp["cursor_look"])
        self.attach(self.cursor_look, 0, 4, 2, 1)

        pet_dir_hint = " / ".join(str(p) for p in pets_dirs(pack_dirs))
        note(5, f"兼容 Codex pet.json（v1/v2 PNG 或 WebP）。素材目录：{pet_dir_hint}。左键轻点跳一跳，连点挥手送爱心。拖拽移动，右键可切换大小。")

        self._has_packs = bool(packs)
        self._comp_initial = comp

    def values(self) -> dict:
        return {
            "style": self.style_combo.get_active_id() or "auto",
            "pet_id": (self.pet_combo.get_active_id() if self._has_packs else self._comp_initial["pet_id"]) or "dafeiyu",
            "size": self.size_spin.get_value_as_int(),
            "edge_peek": self.edge_peek.get_active(),
            "cursor_look": self.cursor_look.get_active(),
        }
