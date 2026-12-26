"""Explicit storage policy editor. Safe selection never migrates or cleans a corpus."""

from __future__ import annotations
from pathlib import Path
from gi.repository import Gtk
from dictation_training_data import storage_options, dataset_from_config, mount_for


class CorpusStoragePage(Gtk.Box):
    def __init__(self, collector, parent, runtime_path):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin=12)
        self.collector = collector
        self.parent_dialog = parent
        self.runtime_path = runtime_path
        original = collector.data.options()
        grid = Gtk.Grid(column_spacing=10, row_spacing=10)
        self.pack_start(grid, False, False, 0)

        def row(n, title, w):
            grid.attach(Gtk.Label(label=title, xalign=0), 0, n, 1, 1)
            grid.attach(w, 1, n, 1, 1)
            w.set_hexpand(True)

        self.root = Gtk.Entry()
        self.root.set_text(original["root"])
        row(0, "语料专属目录", self.root)
        choose = Gtk.Button(label="选择目标文件夹…")

        def pick(*_):
            d = Gtk.FileChooserDialog(
                title="选择语料库目录",
                transient_for=parent,
                action=Gtk.FileChooserAction.SELECT_FOLDER,
            )
            d.add_buttons("取消", Gtk.ResponseType.CANCEL, "选择", Gtk.ResponseType.OK)
            try:
                if d.run() == Gtk.ResponseType.OK:
                    self.root.set_text(d.get_filename())
            finally:
                d.destroy()

        choose.connect("clicked", pick)
        grid.attach(choose, 1, 1, 1, 1)
        self.mount = Gtk.Label(xalign=0, wrap=True)
        self.mount.set_text(original["mount"])
        row(2, "必须挂载的文件系统", self.mount)

        def spin(n, title, key, lo, hi):
            w = Gtk.SpinButton.new_with_range(lo, hi, 1)
            w.set_value(original[key])
            w.set_numeric(True)
            row(n, title, w)
            return w

        self.limit = spin(3, "总容量上限（GiB）", "limit_gib", 1, 4096)
        self.retention = spin(4, "未审核保留（日）", "retention_days", 1, 3650)
        self.reserve = spin(5, "数据盘至少空闲（GiB）", "reserve_gib", 1, 4096)
        self.runtime = spin(6, "运行盘至少空闲（GiB）", "runtime_reserve_gib", 1, 4096)
        self.initial = self._values()
        self.root.connect("changed", self.update_mount)
        self.pack_start(
            Gtk.Label(
                label="改目录必须先暂停采集，并等待所有待写语音保存结束。不迁移、不读取其他库录音、不删除旧目录；新库需要显式允许采集。挂载点不在时拒绝采集，不回退根盘。新目录首次开启才建立私有0700/0600文件。",
                xalign=0,
                wrap=True,
            ),
            False,
            False,
            0,
        )
        self.pack_start(
            Gtk.Label(
                label="保存策略本身不清理文件。后续只按新策略处理从未审核的旧样本；已确认、排除、撤回样本和未知文件绝不自动删除。可清空间不足会暂停、不先删光未审核样本。",
                xalign=0,
                wrap=True,
            ),
            False,
            False,
            0,
        )

    def _values(self):
        return {
            "root": self.root.get_text().strip(),
            "mount": self.mount.get_text(),
            "limit_gib": self.limit.get_value_as_int(),
            "retention_days": self.retention.get_value_as_int(),
            "reserve_gib": self.reserve.get_value_as_int(),
            "runtime_reserve_gib": self.runtime.get_value_as_int(),
        }

    def update_mount(self, *_):
        p = Path(self.root.get_text().strip()).expanduser()
        try:
            self.mount.set_text(str(mount_for(p)))
        except Exception:
            self.mount.set_text("无效目录")

    def proposed(self):
        values = self._values()
        if values == self.initial:
            return None
        if values["root"] != self.initial["root"]:
            # Compute mount from new location, not from a stale previous path.
            values["mount"] = str(mount_for(Path(values["root"]).expanduser()))
        cfg = storage_options(values, self.runtime_path)
        data = dataset_from_config(cfg, self.runtime_path)
        data.check_prospective()
        return cfg, data
