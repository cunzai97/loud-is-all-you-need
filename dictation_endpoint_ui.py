"""Local editor for ordered OpenAI-compatible correction routes."""

from gi.repository import Gtk
from dictation_model_config import build_route, loopback


class EndpointDialog(Gtk.Dialog):
    def __init__(self, parent, route, base, new=False):
        super().__init__(title="编辑纠错服务", transient_for=parent, modal=True)
        self.route = route
        self.base = base
        self.new = new
        self.add_buttons("取消", Gtk.ResponseType.CANCEL, "确定", Gtk.ResponseType.OK)
        area = self.get_content_area()
        area.set_border_width(16)
        area.set_spacing(9)
        grid = Gtk.Grid(column_spacing=10, row_spacing=8)
        area.pack_start(grid, False, False, 0)
        effective = dict(base) | route if not new else {}

        def field(n, label, value="", placeholder="", secret=False):
            entry = Gtk.Entry()
            entry.set_activates_default(False)
            entry.set_hexpand(True)
            entry.set_visibility(not secret)
            entry.set_text(value)
            entry.set_placeholder_text(placeholder)
            grid.attach(Gtk.Label(label=label, xalign=0), 0, n, 1, 1)
            grid.attach(entry, 1, n, 1, 1)
            return entry

        self.name = field(0, "显示名称", str(effective.get("name", "") or ""))
        self.address = field(
            1,
            "API 基地址",
            str(effective.get("base_url", "") or ""),
            "http://127.0.0.1:8080/v1",
        )
        self.model = field(
            2,
            "模型 ID",
            str(effective.get("model", "") or ""),
            "留空则自动选择（本机管理器按已准备模型）",
        )
        # Never copy saved secret into widget or reveal it in the list.
        self.key = field(
            3, "新 API 密钥", "", "留空保留原凭据；更换地址默认清除凭据", True
        )
        self.clear = Gtk.CheckButton(
            label="清除该条凭据（包括继承的密钥、环境变量或文件引用）"
        )
        area.pack_start(self.clear, False, False, 0)
        self.enabled = Gtk.CheckButton(label="启用该服务")
        self.enabled.set_active(bool(effective.get("enabled", True)))
        area.pack_start(self.enabled, False, False, 0)
        self.consent = Gtk.CheckButton(
            label="同意本条服务接收语音转写文本（不发送音频）"
        )
        self.consent.set_active(False)
        area.pack_start(self.consent, False, False, 0)
        self.context_permission = Gtk.ComboBoxText()
        for key, label in (
            ("auto", "默认：不发送同次上文及整段复核"),
            ("deny", "禁止发送同次上文及整段复核"),
            ("allow", "明确允许该服务接收同次上文及整段复核"),
        ):
            self.context_permission.append(key, label)
        old_perm = route.get("allow_session_context")
        self.context_permission.set_active_id(
            "allow" if old_perm is True else "deny" if old_perm is False else "auto"
        )
        previous_address = str(effective.get("base_url", "") or "").rstrip("/")

        def address_changed(entry):
            if entry.get_text().strip().rstrip("/") != previous_address:
                self.context_permission.set_active_id("auto")

        self.address.connect("changed", address_changed)
        area.pack_start(self.context_permission, False, False, 0)
        area.pack_start(
            Gtk.Label(
                label="环回地址也可能转发至云端；只有信任该服务时才明确允许上文/整段复核。全文复核仅作手动复制候选。更换地址会重置此授权。",
                xalign=0,
                wrap=True,
            ),
            False,
            False,
            0,
        )
        area.pack_start(
            Gtk.Label(
                label="更换地址不会携带旧凭据。该条启用后，纠错可能把语音转写和近期文本发送给服务；回环代理也可能继续转发至外部。此处只保存配置，不联网测试。",
                wrap=True,
                xalign=0,
            ),
            False,
            False,
            0,
        )
        self.error = Gtk.Label(xalign=0, wrap=True)
        area.pack_start(self.error, False, False, 0)
        self.set_default_size(510, 280)
        self.show_all()

    def edit(self):
        while self.run() == Gtk.ResponseType.OK:
            try:
                route = build_route(
                    self.route,
                    self.base,
                    name=self.name.get_text(),
                    address=self.address.get_text(),
                    model=self.model.get_text(),
                    enabled=self.enabled.get_active(),
                    new_key=self.key.get_text(),
                    clear_key=self.clear.get_active(),
                    new=self.new,
                    consent=self.consent.get_active(),
                )
                permission = self.context_permission.get_active_id()
                if permission == "auto":
                    route.pop("allow_session_context", None)
                else:
                    route["allow_session_context"] = permission == "allow"
                return route
            except (OSError, ValueError) as exc:
                self.error.set_text(str(exc))
        return None


class EndpointPage(Gtk.Box):
    def __init__(self, prefs, parent):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=12)
        self.parent_dialog = parent
        cfg = prefs.get("llm_polish", {})
        cfg = cfg if isinstance(cfg, dict) else {}
        self.base = {k: v for k, v in cfg.items() if k not in ("models", "enabled")}
        routes = cfg.get("models")
        self.items = (
            [dict(x) for x in routes if isinstance(x, dict)]
            if isinstance(routes, list) and routes
            else [{}]
        )
        self.modified = False
        self.pack_start(
            Gtk.Label(
                label="按列表顺序尝试，前一个不可用时回退到下一个。回环地址可能是转发代理，外部接口在纠错时接收文本。本页不显示原密钥、不发送测试请求。保存后用于后续听写。",
                wrap=True,
                xalign=0,
            ),
            False,
            False,
            0,
        )
        self.rows = Gtk.ListStore(bool, str, str, str)
        self.tree = Gtk.TreeView(model=self.rows)
        toggle = Gtk.CellRendererToggle()
        toggle.connect("toggled", self._toggle)
        self.tree.append_column(Gtk.TreeViewColumn("启用", toggle, active=0))
        for i, title in enumerate(("名称", "服务类型", "模型 ID"), 1):
            col = Gtk.TreeViewColumn(title, Gtk.CellRendererText(ellipsize=3), text=i)
            col.set_resizable(True)
            col.set_expand(True)
            self.tree.append_column(col)
        scroll = Gtk.ScrolledWindow()
        scroll.set_min_content_height(170)
        scroll.add(self.tree)
        self.pack_start(scroll, True, True, 0)
        bar = Gtk.Box(spacing=6)
        self.pack_start(bar, False, False, 0)
        for text, callback in (
            ("新增…", lambda *_: self._edit(True)),
            ("编辑…", lambda *_: self._edit(False)),
            ("上移", lambda *_: self._move(-1)),
            ("下移", lambda *_: self._move(1)),
            ("移除", lambda *_: self._remove()),
        ):
            b = Gtk.Button(label=text)
            b.connect("clicked", callback)
            bar.pack_start(b, False, False, 0)
        self.tree.connect("row-activated", lambda *_: self._edit(False))
        self._refresh()

    def _refresh(self, index=None):
        self.rows.clear()
        for r in self.items:
            e = self.base | r
            url = str(e.get("base_url", ""))
            # Table contains no raw endpoint path, credentials, or URL query.
            kind = (
                "本机回环（可能代理）"
                if loopback(url)
                else "外部服务"
                if url
                else "未设置"
            )
            self.rows.append(
                [
                    bool(e.get("enabled", True)),
                    str(e.get("name", "") or "纠错服务"),
                    kind,
                    str(e.get("model", "") or "自动"),
                ]
            )
        if index is not None and 0 <= index < len(self.items):
            self.tree.get_selection().select_path(index)

    def _selected(self):
        model, it = self.tree.get_selection().get_selected()
        return model.get_path(it).get_indices()[0] if it is not None else None

    def _toggle(self, _renderer, path):
        i = int(path)
        if self.items[i].get("enabled", True):
            self.items[i]["enabled"] = False
            self.modified = True
            self._refresh(i)
        else:
            self.tree.get_selection().select_path(i)
            self._edit(False)  # re-enable only through explicit consent dialog

    def _edit(self, new):
        i = self._selected()
        if not new and i is None:
            return
        dlg = EndpointDialog(
            self.parent_dialog, {} if new else self.items[i], self.base, new
        )
        try:
            result = dlg.edit()
        finally:
            dlg.destroy()
        if result is None:
            return
        if new:
            self.items.append(result)
            i = len(self.items) - 1
        else:
            self.items[i] = result
        self.modified = True
        self._refresh(i)

    def _move(self, delta):
        i = self._selected()
        if i is None or not 0 <= i + delta < len(self.items):
            return
        self.items[i], self.items[i + delta] = self.items[i + delta], self.items[i]
        self.modified = True
        self._refresh(i + delta)

    def _remove(self):
        i = self._selected()
        if i is None:
            return
        # Saved only when the parent confirms Save. Keep disabled sentinel to
        # prevent the polisher's empty-model-list fallback from using root URL.
        self.items.pop(i)
        self.modified = True
        self._refresh(min(i, len(self.items) - 1))

    def saved_routes(self):
        return (
            [dict(x) for x in self.items]
            if self.items
            else [
                {
                    "enabled": False,
                    "base_url": "",
                    "api_key": "",
                    "api_key_file": "",
                    "api_key_env": "",
                }
            ]
        )
