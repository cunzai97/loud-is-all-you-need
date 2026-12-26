"""Settings-only UI. The periodic worker never displays, raises or focuses a window."""

from gi.repository import GLib, Gtk
from dictation_learning import GROUPS, key, reviewable_ids


class LearningPage(Gtk.Box):
    def __init__(self, learner):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=7, margin=12)
        self.learner = learner
        self.version = None

        def label(text):
            self.pack_start(Gtk.Label(label=text, xalign=0, wrap=True), False, False, 0)

        label(
            "仅在本机整理近 14 天最多 400 条已投递的听写。模型只看短词及计数，不看整段话或录音。出现次数不是正确率。"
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
        self.tree.get_selection().set_mode(Gtk.SelectionMode.MULTIPLE)
        select_actions = Gtk.Box(spacing=5)
        self.pack_start(select_actions, False, False, 0)
        self.select_all = Gtk.Button(label="全选待审核")
        self.clear_selection = Gtk.Button(label="清空选择")
        self.selection_count = Gtk.Label(xalign=0)
        select_actions.pack_start(self.select_all, False, False, 0)
        select_actions.pack_start(self.clear_selection, False, False, 0)
        select_actions.pack_start(self.selection_count, True, True, 0)
        self.select_all.connect("clicked", self._select_all)
        self.clear_selection.connect("clicked", lambda *_: self.tree.get_selection().unselect_all())
        actions = Gtk.Box(spacing=5)
        self.pack_start(actions, False, False, 0)
        self.buttons = {}
        for choice, title in (
            ("allow", "确认所选作热词"),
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
            "全选只选择可确认的待审核词，已确认、重复、已有手工热词或无效建议不入选。可用 Ctrl/Shift 多选。确认词仅作为本地 ASR 软提示，不强制替换；每次按语境最多使用两个已学词。可撤销，不跟踪其他应用里的修改。"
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
        self._refresh()

    def _analyze(self, *_):
        if not self.learner.launch(manual=True):
            self.learner.status = "听写或后台分析正在进行，请稍后再试。"
        self._refresh()

    def _known_terms(self):
        prefs = self.learner.prefs.get()
        known = prefs.get("hotwords", [])
        return tuple(known) if isinstance(known, (list, tuple)) else ()

    def _selected_rows(self):
        model, paths = self.tree.get_selection().get_selected_rows()
        return [(model[path][0], model[path][4]) for path in paths]

    def _select_all(self, *_):
        state = self.learner.store.snapshot()
        eligible = reviewable_ids(state, self._known_terms())
        selection = self.tree.get_selection()
        selection.unselect_all()
        for row in self.rows:
            if row[0] == "待审核" and row[4] in eligible:
                selection.select_path(row.path)

    def _selection(self):
        rows = self._selected_rows()
        pending = {ident for stage, ident in rows if stage == "待审核"}
        reviewed = {ident for stage, ident in rows if stage in ("已确认", "已忽略")}
        store = self.learner.store
        state = store.snapshot()
        eligible = reviewable_ids(state, self._known_terms())
        deniable = reviewable_ids(state, allow=False)
        unique = len({ident for _, ident in rows}) == len(rows)
        all_pending = unique and bool(rows) and len(pending) == len(rows)
        all_reviewed = unique and bool(rows) and len(reviewed) == len(rows)
        self.select_all.set_sensitive(not store.error and bool(eligible))
        self.clear_selection.set_sensitive(bool(rows))
        self.selection_count.set_text(f"已选 {len(rows)} 条 · 可确认 {len(eligible)} 条")
        self.buttons["allow"].set_label(
            f"确认所选作热词（{len(rows)}）" if rows else "确认所选作热词"
        )
        self.buttons["allow"].set_sensitive(
            not store.error and all_pending and pending.issubset(eligible)
        )
        self.buttons["deny"].set_sensitive(
            not store.error and all_pending and pending.issubset(deniable)
        )
        self.buttons["undo"].set_sensitive(not store.error and all_reviewed)

    def _confirm_batch(self, decision, count):
        action = {"allow": "确认作热词", "deny": "忽略", "undo": "撤销审核决定"}[decision]
        prompt = Gtk.MessageDialog(
            transient_for=self.get_toplevel() if isinstance(self.get_toplevel(), Gtk.Window) else None,
            modal=True, message_type=Gtk.MessageType.QUESTION,
            buttons=Gtk.ButtonsType.OK_CANCEL, text=f"{action} {count} 条所选词？",
        )
        prompt.format_secondary_text(
            "仅对所选词一次性执行。确认词作为按语境选择的本地 ASR 软提示，不强制替换正文。可在本页撤销。"
        )
        try:
            return prompt.run() == Gtk.ResponseType.OK
        finally:
            prompt.destroy()

    def _decide(self, _button, choice):
        selected = self._selected_rows()
        if not selected:
            return
        ids = [ident for _, ident in selected]
        expected = self.version
        if len(ids) > 1 and not self._confirm_batch(choice, len(ids)):
            return
        try:
            self.learner.store.decide_many(
                ids, choice, known_terms=self._known_terms(), expected_state=expected
            )
            action = {"allow": "已确认作热词", "deny": "已忽略", "undo": "已撤销审核决定"}[choice]
            self.learner.status = f"{action} {len(ids)} 条。"
        except (ValueError, KeyError, OSError):
            self.learner.status = "未更改词表：选择已更新、重复、无效、达到上限或未能保存，请重新选择。"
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
