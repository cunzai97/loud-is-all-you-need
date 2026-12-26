"""Hardware inventory and policy editor. Discovery uses OS metadata, not GPU compute."""

from __future__ import annotations
from pathlib import Path
import os
import threading
from gi.repository import GLib, Gtk
from dictation_devices import policy, discover_devices, visible, resolve_python


class DevicePage(Gtk.ScrolledWindow):
    def __init__(self, raw):
        super().__init__()
        self.disposed = False
        self.initial = policy(raw)
        self.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        grid = Gtk.Grid(column_spacing=12, row_spacing=9, margin=12)
        self.add(grid)

        def row(n, label, widget):
            label_widget = Gtk.Label(label=label, xalign=0)
            grid.attach(label_widget, 0, n, 1, 1)
            grid.attach(widget, 1, n, 1, 1)
            widget.set_hexpand(True)

        def spin(n, label, key, lo, hi, step):
            w = Gtk.SpinButton.new_with_range(lo, hi, step)
            w.set_value(self.initial[key])
            w.set_numeric(True)
            row(n, label, w)
            return w

        def entry(n, label, key, placeholder):
            w = Gtk.Entry()
            w.set_text(self.initial[key])
            w.set_placeholder_text(placeholder)
            row(n, label, w)
            return w

        self.order = Gtk.ComboBoxText()
        for k, v in (
            ("rocm_first", "ROCm → CUDA → CPU"),
            ("cuda_first", "CUDA → ROCm → CPU"),
            ("most_free", "按实际空闲显存降序 → CPU"),
        ):
            self.order.append(k, v)
        self.order.set_active_id(self.initial["order"])
        row(0, "自动设备顺序", self.order)
        self.rocm = Gtk.CheckButton(label="允许 AMD ROCm")
        self.rocm.set_active(self.initial["allow_rocm"])
        grid.attach(self.rocm, 0, 1, 2, 1)
        self.cuda = Gtk.CheckButton(label="允许 NVIDIA CUDA")
        self.cuda.set_active(self.initial["allow_cuda"])
        grid.attach(self.cuda, 0, 2, 2, 1)
        self.cards = {}
        for n, backend, name in (
            (3, "rocm", "指定 AMD 物理卡"),
            (4, "cuda", "指定 NVIDIA 物理卡"),
        ):
            combo = Gtk.ComboBoxText()
            self.cards[backend] = combo
            combo.append("", "自动（可核实的卡）")
            if self.initial[backend + "_id"]:
                combo.append(
                    self.initial[backend + "_id"], "已保存的物理卡（正在探测）"
                )
            combo.set_active_id(self.initial[backend + "_id"])
            row(n, name, combo)
        self.inventory_status = Gtk.Label(
            label="正在只读探测显卡…", xalign=0, wrap=True
        )
        grid.attach(self.inventory_status, 0, 5, 2, 1)
        refresh = Gtk.Button(label="刷新设备与显存")
        refresh.connect("clicked", lambda *_: self.refresh())
        grid.attach(refresh, 0, 6, 2, 1)
        self.reserve = spin(7, "GPU 保留空闲（MiB）", "reserve_mib", 2048, 65536, 256)
        self.buffer = spin(8, "模型加载缓冲（MiB）", "extra_mib", 512, 32768, 256)
        self.minimum = spin(
            9, "额外最低空闲门（MiB）0=自动", "min_free_mib", 0, 131072, 256
        )
        self.threads = spin(10, "CPU 线程数", "cpu_threads", 1, 128, 1)
        self.python = entry(11, "ASR Python 解释器", "asr_python", "留空使用安装环境")
        self.rocm_path = entry(
            12, "ROCm Python 环境目录", "rocm_venv", "留空使用安装环境"
        )
        self.untested = Gtk.CheckButton(
            label="允许尝试未实测的 ROCm 架构（可能无法加载，将回退 CPU）"
        )
        self.untested.set_active(self.initial["allow_untested_rocm"])
        grid.attach(self.untested, 0, 13, 2, 1)
        grid.attach(
            Gtk.Label(
                label="保守门取型号/权重需求与自定义最低值较大者，加载前后核对同一物理卡。已有进程可见设备限制与显式启动环境优先。未能证明映射时不猜索引；CPU仍会检查真实可用内存。保存不加载模型，下一轮听写生效。",
                wrap=True,
                xalign=0,
            ),
            0,
            14,
            2,
            1,
        )
        grid.attach(
            Gtk.Label(
                label="启动环境可覆盖 Python/ROCm路径/CPU线程（SLASH_ASR_PYTHON、DICTATION_ROCM_VENV、DICTATION_CPU_THREADS）；实际解释器："
                + str(resolve_python(self.initial)),
                wrap=True,
                xalign=0,
            ),
            0,
            15,
            2,
            1,
        )
        self.connect("destroy", lambda *_: setattr(self, "disposed", True))
        self.refresh()

    def refresh(self):
        self.inventory_status.set_text("正在只读探测显卡…")

        def work():
            inventory = discover_devices()

            def apply():
                if self.disposed:
                    return False
                for backend, combo in self.cards.items():
                    selected = combo.get_active_id() or ""
                    combo.remove_all()
                    combo.append("", "自动（可核实的卡）")
                    found = set()
                    for g in inventory:
                        if g.backend != backend:
                            continue
                        ident = (
                            selected if selected and selected in (g.id, g.pci) else g.id
                        )
                        found.add(ident)
                        note = (
                            "" if visible(g, inventory) else " · 不可核实/受可见性限制"
                        )
                        combo.append(
                            ident,
                            f"{g.name} · {g.pci} · {g.free_mib}/{g.total_mib} MiB{note}",
                        )
                    if selected and selected not in found:
                        combo.append(selected, "保留已保存卡（当前不可见）")
                    combo.set_active_id(selected)
                self.inventory_status.set_text(
                    f"发现 {len(inventory)} 张物理卡；无可用工具、映射不明或显存不足时使用 CPU。"
                    if inventory
                    else "没有可核实的物理GPU；将安全回退 CPU。"
                )
                return False

            GLib.idle_add(apply)

        threading.Thread(target=work, daemon=True, name="asr-device-discovery").start()

    def values(self):
        out = {
            "order": self.order.get_active_id(),
            "allow_rocm": self.rocm.get_active(),
            "allow_cuda": self.cuda.get_active(),
            "rocm_id": self.cards["rocm"].get_active_id() or "",
            "cuda_id": self.cards["cuda"].get_active_id() or "",
            "reserve_mib": self.reserve.get_value_as_int(),
            "extra_mib": self.buffer.get_value_as_int(),
            "min_free_mib": self.minimum.get_value_as_int(),
            "cpu_threads": self.threads.get_value_as_int(),
            "asr_python": self.python.get_text().strip(),
            "rocm_venv": self.rocm_path.get_text().strip(),
            "allow_untested_rocm": self.untested.get_active(),
        }
        for k, kind in (("asr_python", "python"), ("rocm_venv", "directory")):
            value = out[k]
            if value and value != self.initial[k]:
                p = Path(value).expanduser()
                if not p.is_absolute() or not (
                    p.is_file() and os.access(p, os.X_OK)
                    if kind == "python"
                    else p.is_dir()
                ):
                    raise ValueError(
                        "请输入现有绝对路径："
                        + ("ASR Python" if k == "asr_python" else "ROCm 环境")
                    )
                out[k] = str(p)
        return policy(out)
