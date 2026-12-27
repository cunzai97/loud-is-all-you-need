"""Validated preferences and a native GTK3 editor for dictation."""
from __future__ import annotations

import sqlite3

import gi

gi.require_version("Gtk", "3.0")
from gi.repository import Gtk


def recording_settings(prefs, defaults):
    raw = prefs.get("recording", {})
    raw = raw if isinstance(raw, dict) else {}

    def bounded(key, lower, upper):
        try:
            value=defaults[key] if key in defaults.get("locks",()) else raw.get(key,defaults[key])
            return min(upper, max(lower, int(value)))
        except (TypeError, ValueError, OverflowError):
            return min(upper, max(lower, int(defaults[key])))

    device = defaults["asr_device"] if "asr_device" in defaults.get("locks",()) else raw.get("asr_device",defaults["asr_device"])
    if device not in ("auto", "rocm", "cuda", "cpu"):
        device = defaults["asr_device"]
    return {"silence_ms": bounded("silence_ms", 500, 5000),
            "drain_ms": bounded("drain_ms", 0, 1200),
            "asr_idle_seconds": bounded("asr_idle_seconds", 0, 3600),
            "asr_device": device}


class SettingsDialog(Gtk.Dialog):
    def __init__(self, parent, store, defaults, learner=None, corpus=None, history_editor=None):
        super().__init__(title="语音输入 · 设置", transient_for=parent, modal=True)
        self.store = store
        self.recording_locks=defaults.get("locks",())
        self.set_default_size(560, 520)
        self.add_buttons("取消", Gtk.ResponseType.CANCEL, "保存", Gtk.ResponseType.OK)
        self.set_default_response(Gtk.ResponseType.OK)
        prefs = store.get()
        cfg = recording_settings(prefs, defaults)
        box = self.get_content_area()
        box.set_border_width(18)
        box.set_spacing(12)
        self.status = Gtk.Label(xalign=0, wrap=True)
        tabs = Gtk.Notebook()
        tabs.set_scrollable(True)
        box.pack_start(tabs, True, True, 0)
        box.pack_start(self.status, False, False, 0)

        def page(title, scrollable=False):
            grid = Gtk.Grid(column_spacing=16, row_spacing=12, margin=12)
            if scrollable:
                scroll = Gtk.ScrolledWindow()
                scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
                scroll.add(grid)
                tabs.append_page(scroll, Gtk.Label(label=title))
            else:
                tabs.append_page(grid, Gtk.Label(label=title))
            return grid

        def row(grid, n, title, control):
            label = Gtk.Label(label=title, xalign=0)
            grid.attach(label, 0, n, 1, 1)
            grid.attach(control, 1, n, 1, 1)
            control.set_hexpand(True)

        def note(grid, n, text):
            grid.attach(Gtk.Label(label=text, xalign=0, wrap=True), 0, n, 2, 1)

        def spin(value, lo, hi, step):
            w = Gtk.SpinButton.new_with_range(lo, hi, step)
            w.set_value(value)
            w.set_numeric(True)
            return w

        general = page("录音与识别")
        self.device = Gtk.ComboBoxText()
        for key, label in (("auto", "自动选卡"), ("rocm", "AMD / ROCm"),
                           ("cuda", "NVIDIA / CUDA"), ("cpu", "CPU")):
            self.device.append(key, label)
        self.device.set_active_id(cfg["asr_device"])
        row(general, 0, "ASR 设备", self.device)
        self.idle = spin(cfg["asr_idle_seconds"], 0, 3600, 5)
        row(general, 1, "空闲卸载（秒）", self.idle)
        self.silence = spin(cfg["silence_ms"], 500, 5000, 100)
        row(general, 2, "自动分段静音（毫秒）", self.silence)
        self.drain = spin(cfg["drain_ms"], 0, 1200, 50)
        row(general, 3, "结束后继续收音（毫秒）", self.drain)
        self.preview = Gtk.CheckButton(label="录音时显示实时识别预览")
        self.preview.set_active(bool(prefs.get("live_preview", True)))
        general.attach(self.preview, 0, 4, 2, 1)
        note(general, 5, "空闲卸载设为 0 表示不自动卸载。设备设置在下一次听写生效。句尾漏字时，可适当延长结束后的收音时间。")
        for key, widget in (("asr_device",self.device),("silence_ms",self.silence),("asr_idle_seconds",self.idle)):
            if key in self.recording_locks:widget.set_sensitive(False)
        if self.recording_locks:note(general,6,"部分录音字段由命令行或启动环境锁定。")
        from dictation_device_ui import DevicePage
        self.device_page=DevicePage(prefs.get("device_policy",{}))
        tabs.append_page(self.device_page,Gtk.Label(label="计算设备"))

        self.model_path=None
        self.model_variant=None
        self.model_locked=bool(defaults.get("asr_model_locked"))
        if "asr_model_path" in defaults:
            from dictation_model_config import local_asr_directory
            model_page=page("ASR 模型")
            model_pref=prefs.get("recording",{})
            initial=defaults["asr_model_path"] if self.model_locked else model_pref.get("asr_model_path") or defaults["asr_model_path"]
            self.model_path=Gtk.Entry()
            self.model_path.set_text(str(initial))
            self.model_path.set_placeholder_text("本地 Qwen3-ASR-…-hf 模型目录")
            self.model_variant=Gtk.ComboBoxText()
            self.model_variant.append("0.6B","Qwen3-ASR 0.6B（轻量）")
            self.model_variant.append("1.7B","Qwen3-ASR 1.7B（较强）")
            actual=model_pref.get("asr_model_variant","1.7B")
            try:
                _,actual,_=local_asr_directory(initial,details=True)
            except (OSError,ValueError,TypeError):pass
            self.model_variant.set_active_id(actual if actual in ("0.6B","1.7B") else "1.7B")
            self.initial_model=(self.model_path.get_text(),self.model_variant.get_active_id())
            row(model_page,0,"模型型号",self.model_variant)
            row(model_page,1,"模型目录",self.model_path)
            browse=Gtk.Button(label="选择本地模型目录…")
            def pick(*_):
                dialog=Gtk.FileChooserDialog(title="选择本地 Qwen3-ASR 模型",transient_for=self,
                    action=Gtk.FileChooserAction.SELECT_FOLDER)
                dialog.add_buttons("取消",Gtk.ResponseType.CANCEL,"选择",Gtk.ResponseType.OK)
                try:
                    if dialog.run()==Gtk.ResponseType.OK:
                        self.model_path.set_text(dialog.get_filename())
                        try:
                            _,variant,_=local_asr_directory(dialog.get_filename(),details=True)
                            self.model_variant.set_active_id(variant)
                        except (OSError,ValueError,TypeError) as exc:self.status.set_text(str(exc))
                finally:dialog.destroy()
            browse.connect("clicked",pick)
            model_page.attach(browse,0,2,2,1)
            for w in (self.model_path,self.model_variant,browse):w.set_sensitive(not self.model_locked)
            note(model_page,3,"仅支持已完整下载的官方 Transformers HF 格式 0.6B、1.7B。保存只校验本地结构和权重文件是否齐备，不下载、不加载；下一轮主动听写才应用。")
            note(model_page,4,"设备在「录音与识别」设置。显存不足时优先保护其他程序并使用 CPU；无法保证在任意硬件上的瞬时显存峰值。")
            if self.model_locked:note(model_page,5,"模型目录由启动参数或环境变量锁定，请在启动配置中更改。")

        privacy=page("文本记录")
        self.text_history=Gtk.CheckButton(label="在本机保存已识别转写文本，供持续学习使用")
        self.text_history.set_active(bool(prefs.get("persist_text_history",False)))
        privacy.attach(self.text_history,0,0,2,1)
        note(privacy,1,"新安装默认关闭；旧版曾保存的历史迁移保留原设置。取消勾选并保存后不再新增正文，不清除已有记录。最近四次的内存复制不依赖这个开关。")
        def clear(*_):
            dialog=Gtk.MessageDialog(transient_for=self,modal=True,message_type=Gtk.MessageType.WARNING,
                buttons=Gtk.ButtonsType.OK_CANCEL,text="清除本机持久化转写历史？")
            dialog.format_secondary_text("只清除历史正文文件，之前已确认的热词、个人语料及当前内存最近四次文本不受影响。")
            try:confirmed=dialog.run()==Gtk.ResponseType.OK
            finally:dialog.destroy()
            if not confirmed:return
            try:
                if learner is not None:learner.cancel()
                from dictation_polish import clear_text_history
                clear_text_history()
                self.status.set_text("已清除本机转写正文历史")
            except OSError as exc:self.status.set_text("清理未完成："+str(exc))
        clear_button=Gtk.Button(label="清除持久化转写历史…")
        clear_button.connect("clicked",clear)
        privacy.attach(clear_button,0,2,2,1)

        dictionary = page("个人词典")
        self.coding = Gtk.ComboBoxText()
        for key, label in (("auto", "自动判断语境"), ("on", "启用开发术语"), ("off", "仅个人词典")):
            self.coding.append(key, label)
        self.coding.set_active_id(prefs.get("coding_mode", "auto"))
        row(dictionary, 0, "语境提示", self.coding)
        note(dictionary, 1, "每行一个热词，例如 Testchip、显存。先列最常用的词；热词是提示，不会强制替换相近词。")
        self.hotwords = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.hotwords.get_buffer().set_text("\n".join(str(w) for w in prefs.get("hotwords", [])))
        scroll = Gtk.ScrolledWindow()
        scroll.set_min_content_height(190)
        scroll.set_vexpand(True)
        scroll.add(self.hotwords)
        dictionary.attach(scroll, 0, 2, 2, 1)
        note(dictionary, 3, "确定需要的字面纠错，可在纠错规则页手动添加、启停和删除，或用右键「记住一处纠错」。")

        rules_page = page("纠错规则")
        self.rules_changed = False
        self.rules = Gtk.ListStore(bool, str, str, object)
        raw_rules = prefs.get("correction_rules", [])
        for rule in raw_rules:
            if isinstance(rule, dict):
                self.rules.append([bool(rule.get("enabled", True)), str(rule.get("pattern", "")),
                                   str(rule.get("replacement", "")), dict(rule)])
        tree = Gtk.TreeView(model=self.rules)
        toggle = Gtk.CellRendererToggle()
        toggle.set_property("activatable", True)
        toggle.connect("toggled", self._toggle_rule)
        tree.append_column(Gtk.TreeViewColumn("启用", toggle, active=0))
        for heading, index in (("识别词", 1), ("替换为", 2)):
            column = Gtk.TreeViewColumn(heading, Gtk.CellRendererText(), text=index)
            column.set_resizable(True)
            column.set_expand(True)
            tree.append_column(column)
        rules_scroll = Gtk.ScrolledWindow()
        rules_scroll.set_min_content_height(200)
        rules_scroll.set_vexpand(True)
        rules_scroll.add(tree)
        rules_page.attach(rules_scroll, 0, 0, 2, 1)
        add_box = Gtk.Box(spacing=6)
        self.rule_pattern = Gtk.Entry()
        self.rule_pattern.set_placeholder_text("填写实际识别到的词")
        self.rule_replacement = Gtk.Entry()
        self.rule_replacement.set_placeholder_text("填写希望使用的写法")
        self.rule_add = Gtk.Button(label="添加纠错")
        self.rule_pattern.connect("activate", self.add_rule)
        self.rule_replacement.connect("activate", self.add_rule)
        self.rule_add.connect("clicked", self.add_rule)
        add_box.pack_start(self.rule_pattern, True, True, 0)
        add_box.pack_start(Gtk.Label(label="→"), False, False, 0)
        add_box.pack_start(self.rule_replacement, True, True, 0)
        add_box.pack_start(self.rule_add, False, False, 0)
        rules_page.attach(add_box, 0, 1, 2, 1)
        delete = Gtk.Button(label="删除所选纠错")
        delete.set_sensitive(False)

        def selection_changed(selection):
            _, iterator = selection.get_selected()
            delete.set_sensitive(iterator is not None)

        def delete_rule(*_args):
            _, iterator = tree.get_selection().get_selected()
            if iterator is not None:
                self.rules.remove(iterator)
                self.rules_changed = True

        tree.get_selection().connect("changed", selection_changed)
        delete.connect("clicked", delete_rule)
        rules_page.attach(delete, 0, 2, 2, 1)
        note(rules_page, 3, "字面纠错会直接改变识别文本。不要将合法的 TypeScript 整体替换成 Testchip。可在上方填写后点「添加纠错」，保存设置后生效；也可用悬浮球右键「记住一处纠错」。{num} 可匹配数字。")

        polish = page("AI 整理", scrollable=True)
        llm = prefs.get("llm_polish", {})
        self.llm = Gtk.CheckButton(label="启用 AI 大模型整理")
        self.llm.set_active(bool(llm.get("enabled")))
        polish.attach(self.llm, 0, 0, 2, 1)
        try:
            wait_ms = min(8000, max(0, float(llm.get("wait_ms", 1600))))
        except (TypeError, ValueError, OverflowError):
            wait_ms = 1600
        self.wait = spin(wait_ms, 0, 8000, 100)
        row(polish, 1, "最大等待时间（毫秒）", self.wait)
        self.prewarm = Gtk.CheckButton(label="开始录音时预热整理模型")
        self.prewarm.set_active(bool(llm.get("prewarm_on_record", True)))
        polish.attach(self.prewarm, 0, 2, 2, 1)
        from dictation_context import review_settings
        review = review_settings(llm)
        self.segment_mode = Gtk.ComboBoxText()
        self.segment_mode.append("current", "实时当前段（立即提交）")
        self.segment_mode.append("pair", "滚动双段（上一段等下一段）")
        self.segment_mode.append("batch", "按字数异步整理（停止后整次输入）")
        self.segment_mode.set_active_id(llm.get("segment_mode") if llm.get("segment_mode") in ("pair", "batch") else "current")
        row(polish, 3, "分段纠错", self.segment_mode)
        self.context_chars = spin(review.context_chars, 0, 2400, 100)
        row(polish, 4, "同次听写近期前文字数", self.context_chars)
        self.final_review = Gtk.CheckButton(label="听写结束后再全文复核（候选只供手动复制）")
        self.final_review.set_active(llm.get("final_review") is True)
        polish.attach(self.final_review, 0, 5, 2, 1)
        self.final_review_wait = spin(review.final_review_wait_ms, 3000, 30000, 1000)
        row(polish, 6, "全文复核最长等待（毫秒）", self.final_review_wait)
        from dictation_batch import threshold, MIN_CHARS, MAX_CHARS
        self.batch_chars = spin(threshold(llm.get("batch_chars", 160)), MIN_CHARS, MAX_CHARS, 20)
        row(polish, 7, "批量整理字数（Unicode）", self.batch_chars)
        self.batch_delivery = Gtk.ComboBoxText()
        self.batch_delivery.append("preview", "预览后一次粘贴（回车采用本地稿）")
        self.batch_delivery.append("paste", "粘贴优先（替换剪贴板和鼠标选区）")
        self.batch_delivery.append("session", "保护原剪贴板，安全时粘贴")
        self.batch_delivery.append("copy", "停止后仅留存，右键手动复制")
        delivery = llm.get("batch_delivery")
        self.batch_delivery.set_active_id(delivery if delivery in ("copy", "paste", "preview") else "session")
        row(polish, 8, "批量模式投递", self.batch_delivery)
        self.batch_delivery.set_tooltip_text("预览模式等润色完成后只粘贴一次。出现回车提示时，按回车只填入本地稿，不发送。预览和粘贴优先均覆盖剪贴板和鼠标选区。\n粘贴优先会先贴本地稿。仅当能确认原输入框中本次插入的文字和准确选区时，才自动替换本地稿。无法确认、切换输入框或修改正文后，只复制润色稿，不发送撤销键。")
        from dictation_polish import LIGHT_STYLE_PROMPT
        self.polish_style = Gtk.ComboBoxText()
        self.polish_style.append("light", "内置 AI 编程润色（保结构去口癖）")
        self.polish_style.append("prompt", "需求描述整理（清晰任务指令）")
        self.polish_style.append("custom", "自定义提示词")
        cur_style = llm.get("style", "light")
        self.polish_style.set_active_id(cur_style if cur_style in ("light", "prompt", "custom") else "light")
        row(polish, 9, "润色提示词", self.polish_style)
        prompt_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self.custom_prompt = Gtk.TextView()
        self.custom_prompt.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self.custom_prompt.get_buffer().set_text(str(llm.get("custom_prompt", "")))
        prompt_scroll = Gtk.ScrolledWindow()
        prompt_scroll.set_min_content_height(110)
        prompt_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        prompt_scroll.add(self.custom_prompt)
        prompt_box.pack_start(prompt_scroll, True, True, 0)
        load_default_btn = Gtk.Button(label="载入内置 AI 编程模板作为起点")
        def load_builtin_prompt(*_):
            self.polish_style.set_active_id("custom")
            self.custom_prompt.get_buffer().set_text(LIGHT_STYLE_PROMPT)
        load_default_btn.connect("clicked", load_builtin_prompt)
        prompt_box.pack_start(load_default_btn, False, False, 0)
        row(polish, 10, "自定义提示词内容", prompt_box)
        def style_widgets(*_):
            is_custom = self.polish_style.get_active_id() == "custom"
            self.custom_prompt.set_sensitive(is_custom)
        self.polish_style.connect("changed", style_widgets)
        style_widgets()
        def batch_widgets(*_):
            enabled = self.segment_mode.get_active_id() == "batch"
            self.batch_chars.set_sensitive(enabled)
            self.batch_delivery.set_sensitive(enabled)
            self.prewarm.set_sensitive(not enabled)
            self.final_review.set_sensitive(not enabled)
            self.final_review_wait.set_sensitive(not enabled)
            self.context_chars.set_sensitive(not enabled)
        self.segment_mode.connect("changed", batch_widgets)
        batch_widgets()
        note(polish, 11, "按字数模式：ASR 一直独立运行并预览，约达到字数才异步整理（优先句尾；超长单段保留原稿），停止后一次尝试输入整次文稿。短话只整理一次；超过设置的等待时间、队满或失败时保留本地文字。此模式不预热、不额外全文复核、不扩展前批上下文；复制模式不发粘贴键。成功发键不等于目标应用确认，需核对；不会把实时整理稿当作训练金标。")
        note(polish, 12, "双段会延后上一段到下句出现；停止录音时提交剩余段。超时保留已有可信文字，已经提交的文字不会被自动覆盖。全文候选经核对后右键复制（最多4000字）。只有确认的本机服务或在纠错服务页明确授权接收同次前文／全文的服务才会收到扩展文本；回环地址也可能转发到云端。")
        from dictation_endpoint_ui import EndpointPage
        self.endpoints = EndpointPage(prefs,self)
        tabs.append_page(self.endpoints,Gtk.Label(label="纠错服务"))
        self.history_editor = history_editor
        self.history_entries = []
        if history_editor is not None:
            from dictation_history_hotkeys import migrate
            shortcuts = page("快捷键")
            self.record_key=Gtk.Entry()
            self.record_key.set_text(history_editor.record_label if history_editor.locked else
                                     str(prefs.get("record_hotkey", history_editor.default_spec)))
            self.record_key.set_sensitive(not history_editor.locked)
            row(shortcuts,0,"开始／结束录音",self.record_key)
            try:values=migrate(prefs.get("history_hotkeys",["","","",""]))
            except ValueError:values=("","","","")
            for i,label in enumerate(("复制上次","复制上上次","复制上上上次","复制上上上上次")):
                entry=Gtk.Entry()
                entry.set_text(values[i] if isinstance(values[i],str) else "")
                entry.set_placeholder_text(f"例如 Alt+{('Z','X','C','V')[i]}（留空禁用）")
                entry.set_icon_from_icon_name(Gtk.EntryIconPosition.SECONDARY,"edit-clear-symbolic")
                entry.connect("icon-press",lambda field,*_:field.set_text(""))
                self.history_entries.append(entry)
                row(shortcuts,i+1,label,entry)
            reset=Gtk.Button(label="恢复默认（录音 Ctrl+Alt，历史清空）")
            def restore(*_):
                if not history_editor.locked:self.record_key.set_text("Ctrl+Alt")
                for entry in self.history_entries:entry.set_text("")
            reset.connect("clicked",restore)
            shortcuts.attach(reset,0,5,2,1)
            note(shortcuts,6,"录音为按一下开始、再按一下结束；Ctrl+Alt 等纯修饰键在全部松开时触发，普通主键组合按下触发。保存即生效。")
            note(shortcuts,7,"历史键只复制完整文字、不粘贴，听写空闲才执行。全局监听不独占按键，Alt+Z/X/C/V 等也可能触发前台应用或系统，请避免其已有组合。")
            if history_editor.locked:note(shortcuts,8,"录音键由启动参数或环境变量锁定。")

        if learner is not None:
            from dictation_learning_ui import LearningPage
            self.learning = LearningPage(learner)
            tabs.append_page(self.learning, Gtk.Label(label="持续学习"))
        if corpus is not None:
            from dictation_training_ui import CorpusPage
            self.corpus_page = CorpusPage(corpus, self)
            tabs.append_page(self.corpus_page, Gtk.Label(label="个人语料"))
            from dictation_corpus_storage_ui import CorpusStoragePage
            self.corpus_storage=CorpusStoragePage(corpus,self,store.path.parent)
            tabs.append_page(self.corpus_storage,Gtk.Label(label="语料存储"))
        from dictation_companion_ui import CompanionPage
        self.companion_page = CompanionPage(prefs)
        tabs.append_page(self.companion_page, Gtk.Label(label="桌宠与唤醒"))
        self.show_all()

    def _toggle_rule(self, _renderer, path):
        self.rules[path][0] = not self.rules[path][0]
        self.rules_changed = True

    def add_rule(self, *_args):
        pattern = self.rule_pattern.get_text().strip()
        replacement = self.rule_replacement.get_text().strip()
        if not pattern:
            self.status.set_text("纠错规则需要填写识别词")
            return
        if not replacement:
            self.status.set_text("纠错规则需要填写替换为的内容")
            return
        if pattern == replacement:
            self.status.set_text("识别词和替换内容不能相同")
            return
        if pattern == "{num}" or pattern.count("{num}") > 1:
            self.status.set_text("识别词中的 {num} 最多使用一次，且不能单独使用")
            return
        for row in self.rules:
            if row[1] == pattern:
                row[2] = replacement
                row[0] = True
                row[3] = {**row[3], "pattern": pattern, "replacement": replacement, "enabled": True}
                verb = "已更新"
                break
        else:
            self.rules.append([True, pattern, replacement,
                               {"pattern": pattern, "replacement": replacement,
                                "enabled": True, "literal_word": True}])
            verb = "已添加"
        self.rules_changed = True
        self.rule_pattern.set_text("")
        self.rule_replacement.set_text("")
        self.status.set_text(f"{verb}纠错规则：{pattern} → {replacement}（保存后生效）")

    def edit(self):
        while self.run() == Gtk.ResponseType.OK:
            buf = self.hotwords.get_buffer()
            words = list(dict.fromkeys(s.strip() for s in
                                      buf.get_text(buf.get_start_iter(), buf.get_end_iter(), True).splitlines()
                                      if s.strip()))
            changes = {"recording": {"silence_ms": self.silence.get_value_as_int(),
                                      "drain_ms": self.drain.get_value_as_int(),
                                      "asr_idle_seconds": self.idle.get_value_as_int(),
                                      "asr_device": self.device.get_active_id()},
                       "coding_mode": self.coding.get_active_id(),
                       "hotwords": words,
                       "live_preview": self.preview.get_active(),
                       "llm_polish": {"enabled": self.llm.get_active(),
                                      "wait_ms": self.wait.get_value_as_int(),
                                      "prewarm_on_record": self.prewarm.get_active(),
                                      "segment_mode": self.segment_mode.get_active_id(),
                                      "batch_chars": self.batch_chars.get_value_as_int(),
                                      "batch_delivery": self.batch_delivery.get_active_id(),
                                      "style": self.polish_style.get_active_id(),
                                      "custom_prompt": self.custom_prompt.get_buffer().get_text(
                                          self.custom_prompt.get_buffer().get_start_iter(),
                                          self.custom_prompt.get_buffer().get_end_iter(),
                                          False,
                                      ).strip(),
                                      "context_chars": self.context_chars.get_value_as_int(),
                                      "final_review": self.final_review.get_active(),
                                      "final_review_wait_ms": self.final_review_wait.get_value_as_int()}}
            if self.rules_changed:
                changes["correction_rules"] = [
                    {**row[3], "enabled": row[0]} for row in self.rules
                ]
            try:
                changes["persist_text_history"]=self.text_history.get_active()
                for locked in self.recording_locks:changes["recording"].pop(locked,None)
                chosen=self.device_page.values()
                if chosen!=self.device_page.initial:changes["device_policy"]=chosen
                if self.model_path is not None and not self.model_locked:
                    selection=(self.model_path.get_text(),self.model_variant.get_active_id())
                    if selection!=self.initial_model:
                        from dictation_model_config import local_asr_directory
                        changes["recording"]["asr_model_path"]=local_asr_directory(*selection)
                        changes["recording"]["asr_model_variant"]=selection[1]
                if self.endpoints.modified:
                    changes["llm_polish"]["models"]=self.endpoints.saved_routes()
                if self.history_editor is not None:
                    proposed = [entry.get_text() for entry in self.history_entries]
                    record, _group, _release, labels, _groups = self.history_editor.validate_all(self.record_key.get_text(), proposed)
                    if not self.history_editor.locked:changes["record_hotkey"] = record
                    changes["history_hotkeys"] = list(labels)
                if hasattr(self, "companion_page"):
                    comp_cfg, wake_cfg = self.companion_page.values()
                    changes["companion"] = comp_cfg
                    changes["wake_word"] = wake_cfg
                proposed=self.corpus_storage.proposed() if hasattr(self,"corpus_storage") else None
                if proposed:
                    corpus_cfg,corpus_data=proposed
                    changes["corpus"]=corpus_cfg
                    self.corpus_page.collector.configure(corpus_data,lambda:self.store.update_settings(changes))
                else:self.store.update_settings(changes)
                if hasattr(self,"corpus_page"):
                    self.corpus_page.commit_enable()
                return True
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                self.status.set_text(f"设置保存失败：{exc}")
        return False
