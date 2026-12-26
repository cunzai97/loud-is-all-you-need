"""No real display or clipboard; simulate X11 ownership and competing copies."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading
import time
from unittest.mock import Mock

import pytest

from dictation_clipboard import (ClipboardGuard, ClipboardRefused, GtkX11Clipboard,
                                _Saved, plain_targets)


PLAIN = ("TARGETS", "TIMESTAMP", "MULTIPLE", "UTF8_STRING", "STRING",
         "TEXT", "COMPOUND_TEXT", "text/plain;charset=UTF-8", "SAVE_TARGETS")


class CopyServer:
    selections = ("clipboard", "primary")

    def __init__(self, primary="selected"):
        self.clock = 0
        self.next_xid = 10
        self.data = {}
        self.copy("clipboard", "original")
        self.copy("primary", primary)
        self.depth = 0
        self.reads = []
        self.claims = []
        self.stores = []
        self.on_snapshot = None
        self.fail_claim = ""
        self.fail_after_claim = ""
        self.fail_restore = ""

    def xid(self):
        self.next_xid += 1
        return self.next_xid

    def copy(self, sel, text, targets=PLAIN, owner=None):
        # Independent user copy. X11 may reuse its owner window for new text.
        self.clock += 1
        self.data[sel] = (self.xid() if owner is None and text is not None else owner or 0,
                          text, tuple(targets), self.clock)

    def owner(self, sel):
        return self.data[sel][0]

    def text(self, sel):
        value = self.data[sel][1]
        return value.text if isinstance(value, SimpleNamespace) else value

    def new_leases(self, text):
        self.clock += 1
        return {s: SimpleNamespace(xid=self.xid(), text=text, retained=False)
                for s in self.selections}, self.clock

    def snapshot(self, sel, owner, deadline):
        assert self.depth == 0, "external conversion was attempted under a server grab"
        self.reads.append((sel, "targets"))
        if self.on_snapshot:
            self.on_snapshot(sel)
        if self.owner(sel) != owner:
            raise ClipboardRefused("clipboard_changed")
        if not owner:
            return _Saved(owner, None)
        if not plain_targets(self.data[sel][2]):
            raise ClipboardRefused("clipboard_protected")
        self.reads.append((sel, "plain"))
        return _Saved(owner, self.text(sel))

    @contextmanager
    def atomic(self):
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    def claim(self, sel, lease, timestamp):
        assert self.depth
        self.claims.append(sel)
        if sel == self.fail_claim or self.data[sel][3] > timestamp:
            return False
        self.data[sel] = (lease.xid, lease, PLAIN, timestamp)
        if sel == self.fail_after_claim:
            raise RuntimeError("synthetic post-claim failure")
        return True

    def restore(self, sel, lease, text):
        assert self.depth
        assert self.owner(sel) == lease.xid
        if sel == self.fail_restore:
            raise RuntimeError("synthetic restore failure")
        if text is None:
            return None
        self.copy(sel, text)
        return self.owner(sel)

    def retain_original(self, sel, lease, text):
        if self.owner(sel) == lease.xid and text is not None:
            lease.text = text
            lease.retained = True

    def discard(self, lease):
        if not lease.retained:
            for sel in self.selections:
                if self.owner(sel) == lease.xid:
                    self.copy(sel, None)

    def persist(self, sel, owner):
        assert not self.depth, "external manager waited for while grabbed"
        assert self.owner(sel) == owner
        self.stores.append(sel)


@pytest.mark.parametrize("extra", [
    "image/png", "text/html", "text/uri-list", "x-special/gnome-copied-files",
    "application/x-kde-cutselection", "application/octet-stream", "DELETE",
])
@pytest.mark.parametrize("selection", CopyServer.selections)
def test_protected_formats_never_read_or_claim(selection, extra):
    server = CopyServer()
    server.copy(selection, "opaque", PLAIN + (extra,))
    before = server.data.copy()
    guard = ClipboardGuard(server)
    assert not guard.prepare("dictation")
    assert guard.reason == "clipboard_protected"
    assert server.data == before
    assert not server.claims
    assert (selection, "plain") not in server.reads


def test_plain_and_empty_restoration_and_old_timer():
    server = CopyServer(primary=None)
    guard = ClipboardGuard(server)
    assert guard.prepare("first")
    first = guard.generation
    assert guard.prepare("second")
    guard.restore(first)
    assert all(server.text(s) == "second" for s in server.selections)
    guard.restore(guard.generation)
    assert server.text("clipboard") == "original"
    assert server.owner("primary") == 0
    assert not guard.pending


@pytest.mark.parametrize("user_text", ["fresh content", "dictation"])
def test_new_owner_is_not_replaced_even_with_identical_text(user_text):
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("dictation")
    server.copy("clipboard", user_text)
    owner = server.owner("clipboard")
    assert not guard.owns_pending()
    guard.restore()
    assert server.owner("clipboard") == owner
    assert server.text("clipboard") == user_text
    assert server.text("primary") == "selected"


def test_new_rich_copy_during_paste_then_next_result_refused():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("first")
    server.copy("clipboard", "rich", PLAIN + ("text/html",))
    before = server.data["clipboard"]
    assert not guard.prepare("second")
    assert guard.reason == "clipboard_protected"
    assert server.data["clipboard"] == before
    assert server.text("primary") == "selected"


@pytest.mark.parametrize("same_owner", [False, True])
def test_copy_during_snapshot_refused(same_owner):
    server = CopyServer()
    guard = ClipboardGuard(server)

    def new_copy(sel):
        if sel == "primary":
            server.copy("clipboard", "intervening",
                        owner=server.owner("clipboard") if same_owner else None)

    server.on_snapshot = new_copy
    assert not guard.prepare("dictation")
    assert server.text("clipboard") == "intervening"
    assert server.text("primary") == "selected"


@pytest.mark.parametrize("after_claim", [False, True])
def test_partial_claim_rolls_back(after_claim):
    server = CopyServer()
    guard = ClipboardGuard(server)
    if after_claim:
        server.fail_after_claim = "primary"
    else:
        server.fail_claim = "primary"
    assert not guard.prepare("dictation")
    assert server.text("clipboard") == "original"
    assert server.text("primary") == "selected"
    assert not guard.pending


def test_restore_failure_keeps_original_on_own_lease():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("dictation")
    server.fail_restore = "clipboard"
    guard.restore()
    assert server.text("clipboard") == "original"
    assert server.text("primary") == "selected"


def test_focus_or_explicit_copy_invalidates_preflight():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert not guard.prepare("discarded", lambda: False)
    assert not server.claims
    server.on_snapshot = lambda sel: guard.restore() if sel == "primary" else None
    assert not guard.prepare("discarded")
    assert not server.claims
    assert server.text("clipboard") == "original"


def test_bounded_request_ignores_late_callbacks():
    # Real GLib timers without a GDK display: no user's clipboard is accessed.
    from gi.repository import GLib
    adapter = GtkX11Clipboard.__new__(GtkX11Clipboard)
    adapter.GLib = GLib
    assert adapter._request(lambda cb: cb(None, "synthetic"), time.monotonic() + 0.1) == "synthetic"
    callbacks = []
    with pytest.raises(ClipboardRefused):
        adapter._request(callbacks.append, time.monotonic() + 0.02)
    callbacks[0](None, "late")
    assert adapter._request(lambda cb: cb(None, "new"), time.monotonic() + 0.1) == "new"


def test_integration_pending_and_no_replay(monkeypatch):
    from testsupport import app
    import dictation as d
    a = app()
    server = CopyServer()
    a._clipboard_guard = ClipboardGuard(server)
    a.x11.focus.return_value = 5
    a.x11.paste.return_value = True
    jobs = []
    monkeypatch.setattr(d, "GLib", SimpleNamespace(timeout_add=lambda ms, f, *args: jobs.append((f, args))))
    result = {}
    done = threading.Event()
    a._deliver_segment(a.session, "已发送", result, done)
    assert result["state"] == "sent" and a.delivered_count == 1
    assert done.is_set() and not a.pending_text
    a.x11.paste.assert_called_once_with(11)
    for callback, args in jobs:
        callback(*args)
    server.copy("primary", "file", PLAIN + ("text/uri-list",))
    result.clear()
    a._deliver_segment(a.session, "需取回", result, done)
    assert result == {"state": "saved", "reason": "clipboard_protected"}
    assert a.pending_text == "需取回" and a.delivered_count == 1
    a.x11.paste.assert_called_once_with(11)
    assert server.text("primary") == "file"
