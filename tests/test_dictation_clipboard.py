"""No real display or clipboard; simulate X11 ownership and competing copies."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading
import time

import pytest

from dictation_clipboard import (ClipboardGuard, ClipboardRefused, GtkX11Clipboard,
                                _Saved, _GtkLease, DELIVERY_QUIET, plain_targets,
                                _belongs, _time_after, _process_related, PREFETCH_QUIET)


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
        self.auto_ack = True
        self.target_supported = True
        self.readback_ok = True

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
        return {s: SimpleNamespace(xid=self.xid(), text=text, retained=False, read_at=0.0,
                                   read_after_dispatch=False)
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

    def target_clients(self, target, focus):
        return ((0x200000, 0x1fffff),) if target and self.target_supported else ()

    def verify_payload(self, selection, lease, text, deadline):
        assert not self.depth
        return self.readback_ok and self.owner(selection) == lease.xid and self.text(selection) == text

    def bind_targets(self, leases, clients, timestamp):
        pass

    def arm(self, leases, clients):
        self.armed = leases

    def wait_delivery(self, ready, still_owned, timeout):
        # A synthetic successful target read, followed by a full quiet period.
        if self.auto_ack and still_owned():
            self.armed[0].read_at = time.monotonic() - DELIVERY_QUIET - 0.02
            self.armed[0].read_after_dispatch = True
        return ready()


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


def test_restore_failure_keeps_original_snapshot_without_changing_lease_payload():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("dictation")
    server.fail_restore = "clipboard"
    guard.restore()
    assert server.text("clipboard") == "dictation"
    assert server.text("primary") == "selected"
    assert guard.restore_failed and guard.pending["clipboard"].text == "original"
    assert not guard.prepare("must not replace unresolved owner")
    assert guard.reason == "clipboard_restore_failed"
    server.fail_restore = ""
    guard.restore()
    assert server.text("clipboard") == "original" and not guard.pending


def test_native_restore_does_not_change_bytes_for_already_queued_request():
    backend = GtkX11Clipboard.__new__(GtkX11Clipboard)
    lease = _GtkLease(None, 42, "new candidate")
    calls = []

    def set_text(original, _length):
        # Model a queued selection request serviced during ownership transfer.
        calls.append((original, lease.text))

    backend.clips = {"clipboard": SimpleNamespace(set_text=set_text)}
    backend.owner = lambda _: 51
    assert backend.restore("clipboard", lease, "old URL") == 51
    assert calls == [("old URL", "new candidate")] and lease.text == "new candidate"
    backend.owner = lambda _: 42
    with pytest.raises(ClipboardRefused):
        backend.restore("clipboard", lease, "old URL")
    assert lease.text == "new candidate"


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
    from test_dictation import app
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


@pytest.mark.parametrize("fmt", ["text/html", "image/png", "text/uri-list"])
def test_explicit_paste_first_replaces_both_without_reading_old_payload(fmt):
    from test_dictation import app
    a = app()
    server = CopyServer()
    for selection in server.selections:
        server.copy(selection, "opaque", (fmt,))
    a._clipboard_guard = ClipboardGuard(server)
    a.session.segment_mode = "batch"
    a.session.batch_delivery = "paste"
    a.x11.paste.return_value = True
    text = "先核对参数，端口是 1235。" * 60
    result = {}
    a._deliver_segment(a.session, text, result, threading.Event())
    assert result["state"] == "attempted"
    assert not server.reads and all(server.text(s) == text for s in server.selections)
    a.x11.paste.assert_called_once_with(11)
    assert a._clipboard_guard.replaced
    assert a.session.recognized == [text]


@pytest.mark.parametrize("reason", ["focus", "window", "input", "readback"])
def test_paste_first_still_checks_destination_and_payload(reason):
    from test_dictation import app
    a = app()
    server = CopyServer()
    a._clipboard_guard = ClipboardGuard(server)
    a.session.segment_mode = "batch"
    a.session.batch_delivery = "paste"
    a.session.focus = 9
    a.x11.focus.return_value = 8 if reason == "focus" else 9
    a.x11.active_window.return_value = 22 if reason == "window" else 11
    if reason == "input":
        a.session.edited.set()
    server.readback_ok = reason != "readback"
    result = {}
    a._deliver_segment(a.session, "保留草稿", result, threading.Event())
    assert result["state"] == "saved" and a.session.draft == "保留草稿"
    a.x11.paste.assert_not_called()
    if reason != "readback":
        assert not server.claims
        a._write_clipboard.assert_called_once_with("保留草稿")
    else:
        a._write_clipboard.assert_not_called()


def test_first_unacknowledged_lease_cannot_be_destroyed_by_second_pair_segment():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("first")
    assert guard.verify_and_arm("first", guard.target_clients(1))
    guard.mark_dispatched()
    server.auto_ack = False
    assert not guard.wait_consumed()
    current = guard.generation
    owner = server.owner("clipboard")
    assert not guard.prepare("second")
    assert guard.reason == "clipboard_previous_unconfirmed"
    assert server.owner("clipboard") == owner and server.text("clipboard") == "first"
    assert guard.settle_late(current)  # a timer alone does not restore old text
    assert server.text("clipboard") == "first"
    # Actual late consumer, then a quiet period, permits restoration.
    server.armed[0].read_at = time.monotonic() - DELIVERY_QUIET - 0.01
    server.armed[0].read_after_dispatch = True
    assert not guard.settle_late(current)
    assert server.text("clipboard") == "original"
    assert guard.prepare("second")
    assert server.text("clipboard") == "second"
    assert not guard.settle_late(current)  # old timer cannot affect new lease
    assert server.text("clipboard") == "second"


def test_late_unconfirmed_restore_respects_user_new_copy():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("dictated")
    assert guard.verify_and_arm("dictated", guard.target_clients(1))
    guard.mark_dispatched()
    generation = guard.generation
    server.copy("clipboard", "new user copy")
    owner = server.owner("clipboard")
    server.armed[0].read_at = time.monotonic() - DELIVERY_QUIET - 0.01
    server.armed[0].read_after_dispatch = True
    assert not guard.settle_late(generation)
    assert server.text("clipboard") == "new user copy" and server.owner("clipboard") == owner
    # Explicit user restore may release the remaining primary but not overwrite
    # the newer clipboard owned by someone else.
    guard.restore()
    assert server.text("clipboard") == "new user copy"
    assert server.text("primary") == "selected"


def test_readback_mismatch_never_dispatches_key(monkeypatch):
    from test_dictation import app
    import dictation as d
    a = app(); server = CopyServer()
    server.readback_ok = False
    a._clipboard_guard = ClipboardGuard(server)
    a.x11.focus.return_value = 5
    a.x11.paste.return_value = True
    monkeypatch.setattr(d, "GLib", SimpleNamespace(timeout_add=lambda *_: None))
    result = {}
    a._deliver_segment(a.session, "manual only", result, threading.Event())
    assert result == {"state": "saved", "reason": "clipboard_payload_unverified"}
    assert a.pending_text == "manual only"
    a.x11.paste.assert_not_called()
    assert server.text("clipboard") == "original"


def test_dispatched_without_read_keeps_history_and_never_replays(monkeypatch):
    from test_dictation import app
    import dictation as d
    a = app(); server = CopyServer()
    server.auto_ack = False
    a._clipboard_guard = ClipboardGuard(server)
    a.x11.focus.return_value = 5
    a.x11.paste.return_value = True
    jobs = []
    monkeypatch.setattr(d, "GLib", SimpleNamespace(timeout_add=lambda ms, f, *args: jobs.append((f, args))))
    first, second = {}, {}
    done = threading.Event()
    a._deliver_segment(a.session, "possibly pasted", first, done)
    assert first == {"state": "uncertain", "reason": "clipboard_delivery_unconfirmed"}
    assert not a.pending_text and a.session.uncertain_delivery
    assert server.text("clipboard") == "possibly pasted"
    a._deliver_segment(a.session, "not attempted", second, done)
    assert second == {"state": "saved", "reason": "earlier_unsent_text"}
    assert a.pending_text == "not attempted"
    assert a._history_texts()[0] == "possibly pasted not attempted"
    a.x11.paste.assert_called_once_with(11)
    assert jobs[0][0](*jobs[0][1]) is True
    assert server.text("clipboard") == "possibly pasted"


@pytest.mark.parametrize("which", ["manager", "self", "wrong_owner", "old_time",
                                  "metadata", "failed_conversion", "no_event"])
def test_only_target_text_request_counts_as_consumption(which):
    backend = GtkX11Clipboard.__new__(GtkX11Clipboard)
    backend.Gdk = SimpleNamespace(EventType=SimpleNamespace(SELECTION_REQUEST=17))
    lease = _GtkLease(None, 0x810000, "synthetic", clients=((0x200000, 0x1fffff),),
                      dispatch_time=1000)
    request = SimpleNamespace(window=lease.xid, requestor=0x200999, time=1001)
    event = SimpleNamespace(type=17, selection=request)
    data = SimpleNamespace(get_target=lambda: SimpleNamespace(
        name=lambda: "TARGETS" if which == "metadata" else "UTF8_STRING"))
    if which == "manager":
        request.requestor = 0x480001
    elif which == "self":
        request.requestor = 0x810001
    elif which == "wrong_owner":
        request.window = 0x810002
    elif which == "old_time":
        request.time = 999
    elif which == "no_event":
        event = None
    backend.Gtk = SimpleNamespace(get_current_event=lambda: event)
    backend._observe_read(lease, data, request.time, which != "failed_conversion")
    assert lease.read_at == 0.0
    backend.Gtk.get_current_event = lambda: SimpleNamespace(
        type=17, selection=SimpleNamespace(window=lease.xid, requestor=0x200a00,
                                           time=1002))
    backend._observe_read(lease, SimpleNamespace(get_target=lambda: SimpleNamespace(name=lambda: "UTF8_STRING")),
                          1002, True)
    assert lease.read_at > 0


def test_x11_client_ranges_and_modular_timestamp():
    assert _belongs(0x200111, ((0x200000, 0x1fffff),))
    assert not _belongs(0x400111, ((0x200000, 0x1fffff),))
    assert _time_after(10, 0xfffffff0)
    assert not _time_after(0xfffffff0, 10)
    assert not _time_after(0, 10)


def test_process_identity_refuses_shared_ancestor_and_reused_pid(tmp_path):
    def process(pid, parent, start):
        p = tmp_path / str(pid)
        p.mkdir(exist_ok=True)
        # proc/stat fields 3..22: state, ppid, ..., starttime.
        (p / "stat").write_text(f"{pid} (synthetic) S {parent} "
                                + " ".join(["0"] * 17) + f" {start}\n")

    process(50, 1, 5)
    process(100, 50, 10)
    process(101, 100, 20)
    process(102, 50, 30)
    roots = ((100, 10),)
    assert _process_related(100, roots, tmp_path)
    assert _process_related(101, roots, tmp_path)
    assert not _process_related(102, roots, tmp_path)
    process(100, 50, 99)  # reused PID is not the original target
    assert not _process_related(100, roots, tmp_path)
    assert not _process_related(101, roots, tmp_path)


def test_prefetch_receipt_needs_post_key_grace():
    server = CopyServer()
    guard = ClipboardGuard(server)
    assert guard.prepare("prefetched")
    assert guard.verify_and_arm("prefetched", guard.target_clients(1))
    guard.mark_dispatched()
    lease = server.armed[0]
    lease.read_at = time.monotonic() - DELIVERY_QUIET - 0.01
    assert not guard.can_settle()
    guard.dispatched_at = time.monotonic() - PREFETCH_QUIET - 0.01
    assert guard.can_settle()


@pytest.mark.parametrize("stamp", [0, 1001])
def test_enter_needs_direct_post_key_text_request(stamp):
    backend = GtkX11Clipboard.__new__(GtkX11Clipboard)
    backend.Gdk = SimpleNamespace(EventType=SimpleNamespace(SELECTION_REQUEST=17))
    lease = _GtkLease(None, 42, "synthetic", clients=((0x200000, 0x1fffff),), dispatch_time=1000)
    request = SimpleNamespace(window=42, requestor=0x200999, time=stamp)
    backend.Gtk = SimpleNamespace(get_current_event=lambda: SimpleNamespace(type=17, selection=request))
    data = SimpleNamespace(get_target=lambda: SimpleNamespace(name=lambda: "UTF8_STRING"))
    backend._observe_read(lease, data, stamp, True)
    assert not lease.direct_read_at
    lease.waiting_for_enter = True
    request.requestor = 0x480001
    backend._observe_read(lease, data, stamp, True)
    assert not lease.direct_read_at
    request.requestor = 0x200999
    backend._observe_read(lease, data, stamp, True)
    assert lease.direct_read_at
    if stamp == 0:
        assert not lease.read_at and not lease.post_reads


def test_disappearing_field_quits_nested_delivery_loop():
    from unittest.mock import Mock

    loop = Mock()
    loop.is_running.side_effect = lambda: loop.run.called
    glib = Mock()
    glib.MainLoop.return_value = loop
    glib.timeout_add.side_effect = lambda delay, callback: setattr(loop, "run", Mock(side_effect=callback))
    backend = SimpleNamespace(GLib=glib)
    ready = Mock(side_effect=[False, RuntimeError("field gone")])
    assert not GtkX11Clipboard.wait_delivery(backend, ready, lambda: True, 1)
    loop.quit.assert_called_once()
