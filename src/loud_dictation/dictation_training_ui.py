"""Settings panel and explicit human-review dialog for private speech samples."""

from __future__ import annotations

import datetime as dt
import subprocess
import sqlite3
import threading
from gi.repository import GLib, Gtk


def button(title, callback):
    b = Gtk.Button(label=title)
    b.connect("clicked", callback)
    return b


class AsyncActions:
    def run_job(self, operation, done):
        if self.working:
            return
        self.working = True
        self.controls.set_sensitive(False)

        def work():
            try:
                value = operation()
                error = None
            except Exception as e:
                value = None
                error = str(e)

            def finish():
                if not self.disposed:
                    self.working = False
                    self.controls.set_sensitive(True)
                    done(value, error)
                return False

            GLib.idle_add(finish)

        threading.Thread(target=work, name="dictation-corpus-ui", daemon=True).start()


class CorpusPage(Gtk.Box, AsyncActions):
    def __init__(self, collector, parent):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12, margin=12)
        self.collector = collector
        self.parent_dialog = parent
        self.working = self.disposed = False
        self.replacing = False
        self.pending_enable = False
        self.connect("destroy", lambda *_: setattr(self, "disposed", True))
        self.pack_start(Gtk.Label(label="个人 ASR 训练资料", xalign=0), False, False, 0)
        self.pack_start(
            Gtk.Label(
                label="仅在主动听写并正常结束时保存有效片段（16 kHz 单声道 无损 FLAC），不记录待机音频。开启需点主设置保存；取消不启用，取消勾选会立即暂停。新样本只存原始音频和ASR原稿；实时整理稿不进入训练语料。只存设定的本机专属目录，不上传。",
                xalign=0,
                wrap=True,
            ),
            False,
            False,
            0,
        )
        self.controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=7)
        self.pack_start(self.controls, False, False, 0)
        self.enable = Gtk.CheckButton(label="保存后允许本机采集主动听写的语音")
        self.enable.set_active(collector.enabled)
        self.enable.connect("toggled", self._toggle)
        self.controls.pack_start(self.enable, False, False, 0)
        self.summary = Gtk.Label(xalign=0, wrap=True)
        self.summary.set_text("默认不采集，保留期和容量可在「语料存储」页设置。")
        self.pack_start(self.summary, False, False, 0)
        row = Gtk.Box(spacing=6)
        self.controls.pack_start(row, False, False, 0)
        self.review_button = button("审核音频样本…", self._review)
        row.pack_start(self.review_button, False, False, 0)
        row.pack_start(button("导出确认数据…", self._export), False, False, 0)
        row.pack_start(button("刷新容量", lambda *_: self.refresh()), False, False, 0)
        self.message = Gtk.Label(xalign=0, wrap=True)
        self.pack_start(self.message, False, False, 0)
        self.pack_start(
            Gtk.Label(
                label="先人工听审 0.5–1 小时才适合小规模验证；建议 3–5 小时真实且多样的确认语料。确认不是自动训练，已有模型不变。固定 32 条评测音频不进入训练。保护已审核样本；容量/保留期/磁盘余量可在「语料存储」页设置。",
                xalign=0,
                wrap=True,
            ),
            False,
            False,
            0,
        )
        self._timer = GLib.timeout_add_seconds(2, self._status)
        self.connect("destroy", self._destroy)
        self.refresh()

    def _destroy(self, *_):
        self.disposed = True
        if self._timer:
            GLib.source_remove(self._timer)
            self._timer = 0

    def _sync_toggle(self):
        self.replacing = True
        self.enable.set_active(self.collector.enabled or self.pending_enable)
        self.replacing = False

    def _status(self):
        if self.disposed:
            return False
        if not self.working:
            self._sync_toggle()
        self.message.set_text(
            "勾选待确认；点击主设置保存才允许采集。"
            if self.pending_enable
            else self.collector.status
        )
        return True

    def _toggle(self, widget):
        if self.replacing:
            return
        desired = widget.get_active()
        if desired:
            self.pending_enable = not self.collector.enabled
            self._status()
            return
        self.pending_enable = False
        if not self.collector.enabled:
            return

        def done(_r, error):
            if error:
                self.collector.status = "暂停设置未生效：" + error
            self._sync_toggle()
            self.refresh()

        self.run_job(lambda: self.collector.enable(False), done)

    def commit_enable(self):
        if self.pending_enable:
            self.collector.enable(True)
            self.pending_enable = False

    def refresh(self):
        def done(value, error):
            if error:
                self.summary.set_text("容量读取失败：" + error)
                return
            self.summary.set_text(
                f"已用 {value['bytes'] / (1 << 30):.3f} / {self.collector.data.limit / (1 << 30):g} GiB · 待核对 {value['pending']} · 已确认 {value['confirmed']} · 排除 {value['excluded']}\n"
                f"已确认音频时长：{value['confirmed_ms'] / 3600000:.2f} 小时"
            )

        self.run_job(self.collector.data.stats, done)

    def _review(self, *_):
        if self.working:
            return
        dialog = ReviewDialog(self.parent_dialog, self.collector.data)
        try:
            dialog.run()
        finally:
            dialog.destroy()
        self.refresh()

    def _export(self, *_):
        self.collector.status = "正在构建独立快照…"

        def done(value, error):
            if error:
                self.collector.status = "未导出：" + error
            else:
                path, manifest = value
                self.collector.status = f"已导出 {manifest['counts']['train']} 条训练 / {manifest['counts']['validation']} 条验证\n{path}"
                if not all(manifest["counts"].values()):
                    self.collector.status += (
                        "\n集合尚不齐全，继续采集不同时间段再训练。"
                    )
            self.refresh()

        self.run_job(self.collector.data.export, done)


class ReviewDialog(Gtk.Dialog, AsyncActions):
    def __init__(self, parent, data):
        super().__init__(title="审核个人听写样本", transient_for=parent, modal=True)
        self.set_default_size(820, 620)
        self.add_button("关闭", Gtk.ResponseType.CLOSE)
        self.data = data
        self.working = self.disposed = False
        self.playback = None
        self.heard_id = None
        self.selected = None
        self.records = {}
        area = self.get_content_area()
        area.set_spacing(8)
        area.set_border_width(12)
        self.controls = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=7)
        area.pack_start(self.controls, True, True, 0)
        bar = Gtk.Box(spacing=8)
        self.controls.pack_start(bar, False, False, 0)
        self.filter = Gtk.ComboBoxText()
        for k, v in (
            ("pending", "待核对"),
            ("confirmed", "已确认"),
            ("excluded", "已排除"),
        ):
            self.filter.append(k, v)
        self.filter.set_active_id("pending")
        self.filter.connect("changed", lambda *_: self.refresh())
        bar.pack_start(self.filter, False, False, 0)
        bar.pack_start(
            button("刷新（最近200条）", lambda *_: self.refresh()), False, False, 0
        )
        body = Gtk.Paned.new(Gtk.Orientation.HORIZONTAL)
        self.controls.pack_start(body, True, True, 0)
        self.rows = Gtk.ListStore(str, str, str, str)
        self.tree = Gtk.TreeView(model=self.rows)
        for i, title in ((1, "时间"), (2, "秒"), (3, "识别原文")):
            col = Gtk.TreeViewColumn(title, Gtk.CellRendererText(ellipsize=3), text=i)
            col.set_resizable(True)
            self.tree.append_column(col)
        self.tree.get_selection().connect("changed", self.choose)
        left = Gtk.ScrolledWindow()
        left.set_min_content_width(300)
        left.add(self.tree)
        body.pack1(left, False, False)
        right = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        body.pack2(right, True, False)
        self.detail = Gtk.TextView(
            editable=False, cursor_visible=False, wrap_mode=Gtk.WrapMode.WORD_CHAR
        )
        sc = Gtk.ScrolledWindow()
        sc.set_min_content_height(165)
        sc.add(self.detail)
        right.pack_start(sc, True, True, 0)
        actions = Gtk.Box(spacing=6)
        right.pack_start(actions, False, False, 0)
        actions.pack_start(button("试听", self._play), False, False, 0)
        actions.pack_start(button("停止", lambda *_: self._stop()), False, False, 0)
        right.pack_start(
            Gtk.Label(
                label="人工逐字稿（保留实际口语、数字、英文、停顿口癖；不要照抄整理稿）",
                xalign=0,
                wrap=True,
            ),
            False,
            False,
            0,
        )
        self.gold = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        gs = Gtk.ScrolledWindow()
        gs.set_min_content_height(125)
        gs.add(self.gold)
        right.pack_start(gs, True, True, 0)
        draft = Gtk.Button(label="从本段原始识别稿复制（仅编辑草稿）")

        def draft_copy(*_):
            row = self.records.get(self.selected, {})
            self.gold.get_buffer().set_text(row.get("raw", ""))
            self.verified.set_active(False)

        draft.connect("clicked", draft_copy)
        right.pack_start(draft, False, False, 0)
        prepared = Gtk.Button(label="读取训练前离线校对候选（仅草稿）")

        def prepared_copy(*_):
            if not self.selected:
                return
            try:
                from dictation_prelabel import load_latest

                row = load_latest(self.data.root, self.selected)
                if not row:
                    self.message.set_text(
                        "暂无有效离线候选。可先按训练准备CLI生成，再回到本页试听核对。"
                    )
                    return
                text = row.get("candidate")
                if not isinstance(text, str):
                    raise ValueError("候选格式错误")
                self.gold.get_buffer().set_text(text)
                self.verified.set_active(False)
                self.message.set_text(
                    f"仅机器逐字校对草稿：{len(row.get('edits', []))}处文字建议，{len(row.get('uncertain', []))}处不确定；请按本段音频逐字校验。"
                )
                hints = []
                for edit in row.get("edits", [])[:6]:
                    if isinstance(edit, dict):
                        hints.append(
                            str(edit.get("source", ""))[:50]
                            + " → "
                            + str(edit.get("replacement", ""))[:50]
                        )
                for uncertain in row.get("uncertain", [])[:6]:
                    if isinstance(uncertain, dict):
                        hints.append(
                            "待试听："
                            + str(uncertain.get("source", ""))[:50]
                            + "（"
                            + str(uncertain.get("reason", ""))[:80]
                            + "）"
                        )
                if hints:
                    b = self.detail.get_buffer()
                    b.insert(
                        b.get_end_iter(),
                        "\n\n离线校对建议（不是金标）：\n" + "\n".join(hints),
                    )
            except (
                OSError,
                ValueError,
                RuntimeError,
                ImportError,
                sqlite3.Error,
            ) as exc:
                self.message.set_text("候选未读取：" + str(exc))

        prepared.connect("clicked", prepared_copy)
        right.pack_start(prepared, False, False, 0)
        self.verified = Gtk.CheckButton(label="已试听且确认这段录音的真实逐字稿")
        right.pack_start(self.verified, False, False, 0)
        footer = Gtk.Box(spacing=6)
        right.pack_start(footer, False, False, 0)
        self.confirm_button = button("确认真值", lambda *_: self._decide("confirmed"))
        footer.pack_start(self.confirm_button, False, False, 0)
        footer.pack_start(
            button("排除", lambda *_: self._decide("excluded")), False, False, 0
        )
        footer.pack_start(
            button("撤回到待核对", lambda *_: self._decide("pending")), False, False, 0
        )
        footer.pack_start(button("删除样本…", self._delete), False, False, 0)
        self.message = Gtk.Label(xalign=0, wrap=True)
        area.pack_start(self.message, False, False, 0)
        self.connect("destroy", self._destroy)
        self.show_all()
        self.refresh()

    def _destroy(self, *_):
        self.disposed = True
        self._stop()

    def _stop(self):
        process = self.playback
        self.playback = None
        if process and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
            # Reap asynchronously; don't block the user interface.
            threading.Thread(target=process.wait, daemon=True).start()

    def refresh(self):
        tag = self.filter.get_active_id()

        def done(value, error):
            if error:
                self.message.set_text(error)
                return
            self.records = {v["id"]: v for v in value}
            self.rows.clear()
            for v in value:
                self.rows.append(
                    [
                        v["id"],
                        dt.datetime.fromtimestamp(v["created_at"]).strftime(
                            "%m-%d %H:%M"
                        ),
                        f"{v['duration_ms'] / 1000:.1f}",
                        v["raw"][:65],
                    ]
                )
            if len(value):
                self.tree.get_selection().select_path(0)
            else:
                self.choose(self.tree.get_selection())

        self.run_job(lambda: self.data.list(tag), done)

    def choose(self, selection):
        self._stop()
        model, it = selection.get_selected()
        self.selected = model[it][0] if it is not None else None
        row = self.records.get(self.selected, {})
        self.verified.set_active(False)
        self.heard_id = None
        self.gold.get_buffer().set_text(row.get("gold", ""))
        self.detail.get_buffer().set_text(
            (
                "已裁去待机预卷，原识别可能与该片段有差异。\n"
                if row.get("preroll_trimmed_ms")
                else ""
            )
            + f"ASR原稿（仅参考，不是真值）：{row.get('raw', '')}\n\n严格按本片段可试听的音频填写，不补上文或后文，不删嗯/呃、重复、自我修正。听不清可排除。\n人工版本：{row.get('gold_revision', 0)}"
            if row
            else "没有符合条件的录音"
        )

    def _play(self, *_):
        if not self.selected:
            return
        self._stop()
        try:
            path = self.data.audio_path(self.selected)
            self.playback = subprocess.Popen(
                ["/usr/bin/paplay", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            process = self.playback
            ident = self.selected
            self.heard_id = None
            self.verified.set_active(False)

            def completed():
                try:
                    code = process.wait()
                except Exception:
                    code = -1

                def mark():
                    if (
                        not self.disposed
                        and self.playback is process
                        and self.selected == ident
                    ):
                        if code == 0:
                            self.heard_id = ident
                            self.message.set_text("本段试听完成，请核对逐字稿后确认。")
                        else:
                            self.message.set_text("试听未完成，请重试。")
                    return False

                GLib.idle_add(mark)

            threading.Thread(target=completed, daemon=True).start()

        except Exception as e:
            self.message.set_text("无法试听：" + str(e))

    def _decide(self, decision):
        if not self.selected:
            return
        ident = self.selected
        buf = self.gold.get_buffer()
        gold = buf.get_text(buf.get_start_iter(), buf.get_end_iter(), True)
        verified = self.verified.get_active() and self.heard_id == ident
        if decision == "confirmed" and not verified:
            self.message.set_text("请完整试听当前片段，再明确确认真实逐字稿。")
            return

        def done(_value, error):
            if error:
                self.message.set_text(error)
            else:
                self.message.set_text("已保存人工审核版本")
                self.refresh()

        self.run_job(lambda: self.data.review(ident, decision, gold, verified), done)

    def _delete(self, *_):
        if not self.selected:
            return
        dialog = Gtk.MessageDialog(
            transient_for=self,
            modal=True,
            message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.OK_CANCEL,
            text="永久删除这段音频和所有审核版本？",
        )
        dialog.format_secondary_text(
            "只删除当前采集样本。旧导出快照中可能仍有文本或该音频引用；旧快照不再可用于训练。"
        )
        try:
            conf = dialog.run() == Gtk.ResponseType.OK
        finally:
            dialog.destroy()
        if not conf:
            return
        ident = self.selected
        self._stop()

        def done(_r, error):
            self.message.set_text(error or "已删除当前样本")
            self.refresh()

        self.run_job(lambda: self.data.delete_explicit(ident), done)
