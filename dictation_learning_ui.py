"""Settings-only UI. The periodic worker never displays, raises or focuses a window."""

from gi.repository import GLib, Gtk
from dictation_learning import GROUPS, key


class LearningPage(Gtk.Box):
    def __init__(self, learner):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=7, margin=12)
        self.learner = learner
        self.version = None

        def label(text):
            self.pack_start(Gtk.Label(label=text, xalign=0, wrap=True), False, False, 0)

        label(
            "仅在本机整理近 14 天最多 400 条已投递的听写。仅在本机按重复次数整理候选词，不向模型发送原文或录音。出现次数不是正确率。"
        )
        bar = Gtk.Box(spacing=8)
        self.pack_start(bar, False, False, 0)
        self.analyze = Gtk.Button(label="分析历史，生成建议")
        bar.pack_start(self.analyze, False, False, 0)
        self.schedule = Gtk.ComboBoxText()
        for value, text in (
            ("off", "仅手动"),
            ("daily", "每天（空闲时）"),
            ("weekly", "每周（空闲时）"),
        ):
            self.schedule.append(value, text)
        self.schedule.set_active_id(learner.store.snapshot()["interval"])
        bar.pack_start(self.schedule, False, False, 0)
        self.schedule.connect("changed", self._schedule)
        self.analyze.connect("clicked", self._analyze)
        self.rows = Gtk.ListStore(str, str, str, str, str)
        self.tree = Gtk.TreeView(model=self.rows)
        for i, name in enumerate(("状态", "词语", "适用语境", "依据（条数／日期）")):
            column = Gtk.TreeViewColumn(name, Gtk.CellRendererText(), text=i)
            column.set_resizable(True)
            self.tree.append_column(column)
        scroll = Gtk.ScrolledWindow()
        scroll.set_min_content_height(150)
        scroll.add(self.tree)
        self.pack_start(scroll, True, True, 0)
        actions = Gtk.Box(spacing=5)
        self.pack_start(actions, False, False, 0)
        self.buttons = {}
        for choice, title in (
            ("allow", "确认作热词"),
            ("deny", "忽略"),
            ("undo", "撤销决定"),
        ):
            btn = Gtk.Button(label=title)
            btn.connect("clicked", self._decide, choice)
            actions.pack_start(btn, False, False, 0)
            self.buttons[choice] = btn
        self.tree.get_selection().connect("changed", lambda *_: self._selection())
        self.status = Gtk.Label(xalign=0, wrap=True)
        self.pack_start(self.status, False, False, 0)
        label(
            "本页操作即时生效。只把确认词用作本地 ASR 软提示，不做强制替换；可撤销。不跟踪其他应用里的修改。"
        )
        self._refresh()
        self.source = GLib.timeout_add(600, self._refresh)
        self.connect("destroy", self._destroy)

    def _destroy(self, *_):
        if self.source:
            GLib.source_remove(self.source)
            self.source = 0

    def _schedule(self, combo):
        value = combo.get_active_id()
        if value == self.learner.store.snapshot()["interval"]:
            return
        try:
            self.learner.store.interval(value)
        except (ValueError, OSError):
            self.learner.status = "周期未保存，请检查学习数据或磁盘空间。"
            combo.set_active_id(self.learner.store.snapshot()["interval"])

    def _analyze(self, *_):
        if not self.learner.launch(manual=True):
            self.learner.status = "听写或后台分析正在进行，请稍后再试。"
        self._refresh()

    def _selection(self):
        model, it = self.tree.get_selection().get_selected()
        stage = model[it][0] if it is not None else ""
        for choice, btn in self.buttons.items():
            btn.set_sensitive(
                stage in ("已确认", "已忽略") if choice == "undo" else stage == "待审核"
            )

    def _decide(self, _button, choice):
        model, it = self.tree.get_selection().get_selected()
        if it is None:
            return
        try:
            self.learner.store.decide(model[it][4], choice)
        except (ValueError, KeyError, OSError):
            self.learner.status = "未更改词表，请重新选择。"
        self._refresh()

    def _refresh(self):
        # Identity changes only after successful atomic writes; don't disturb
        # selection on idle ticks or while someone is reviewing a word.
        store = self.learner.store
        if self.version is not store.state:
            self.version = store.state
            s = store.snapshot()
            self.rows.clear()
            for row in s["pending"] + list(s["reviewed"].values()):
                status = {"allow": "已确认", "deny": "已忽略"}.get(
                    row.get("decision"), "待审核"
                )
                evidence = f"原文 {row['raw']} · 仅整理 {row['edited_only']} · {row['days']} 天 · 最近 {row['last_day']}"
                self.rows.append(
                    [status, row["term"], GROUPS[row["group"]], evidence, key(row)]
                )
        self.status.set_text(
            "学习文件不可读，未覆盖原文件。" if store.error else self.learner.status
        )
        self.analyze.set_sensitive(not store.error and not self.learner.guard.locked())
        self.schedule.set_sensitive(not store.error)
        self._selection()
        return True
