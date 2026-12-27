"""Real GTK selection integration on a NEW isolated Xvfb, never the desktop.

This exercises actual cross-client selection conversions, not app text entry.
The consumer and unrelated observer have different X11 connections/processes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import threading
import time

import pytest

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent


def _gtk():
    # Refuse direct invocation against an ordinary DISPLAY.
    if (not os.environ.get("SLASH_TEST_ISOLATED_DISPLAY")
            or os.environ["SLASH_TEST_ISOLATED_DISPLAY"] != os.environ.get("DISPLAY")
            or os.environ.get("GDK_BACKEND") != "x11"):
        raise RuntimeError("requires privately launched Xvfb")
    import gi
    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("GdkX11", "3.0")
    from gi.repository import Gtk, Gdk, GLib, GdkX11
    ok, _ = Gtk.init_check()
    assert ok and Gdk.Display.get_default()
    return Gtk, Gdk, GLib


def _consumer():
    Gtk, Gdk, GLib = _gtk()
    window = Gtk.Window()
    entry = Gtk.Entry()
    window.add(entry)
    window.show_all()
    print(window.get_window().get_xid(), flush=True)
    helpers = []
    displays = []
    entry.connect("changed", lambda e: print(json.dumps({"entry": e.get_text()}, ensure_ascii=False),
                                            flush=True))
    entry.connect("activate", lambda e: print(json.dumps({"enter": e.get_text()}), flush=True))

    def command(*_):
        value = sys.stdin.readline().strip()
        if value == "F":
            entry.grab_focus()
            window.get_window().focus(Gdk.CURRENT_TIME)
            print("focused", flush=True)
            return True
        if value == "S":
            # A second X11 connection belonging to the very same process.
            display = Gdk.Display.open(os.environ["DISPLAY"])
            widget = Gtk.Invisible.new_for_screen(display.get_default_screen())
            widget.realize()
            displays.append((display, widget))
            xid = widget.get_window().get_xid()
            Gtk.Clipboard.get_for_display(display, Gdk.SELECTION_CLIPBOARD).request_text(
                lambda _clip, text, *_: print(json.dumps({"xid": xid, "text": text}), flush=True), None)
            return True
        if value == "H":
            # An actual child process with a separate connection, representing
            # an application clipboard helper rather than an unrelated manager.
            child = subprocess.Popen([sys.executable, "-B", str(FILE), "--consumer"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1)
            helpers.append(child)
            xid = int(child.stdout.readline())
            child.stdin.write("C\n"); child.stdin.flush()
            result = json.loads(child.stdout.readline())
            print(json.dumps({"xid": xid, "text": result}), flush=True)
            return True
        if value not in ("C", "P"):
            for child in helpers:
                try:
                    child.stdin.write("Q\n"); child.stdin.flush()
                    child.wait(timeout=2)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    child.kill(); child.wait(timeout=2)
            Gtk.main_quit()
            return False
        which = Gdk.SELECTION_CLIPBOARD if value == "C" else Gdk.SELECTION_PRIMARY
        Gtk.Clipboard.get(which).request_text(
            lambda _clip, text, *_: print(json.dumps(text, ensure_ascii=False), flush=True), None)
        return True

    GLib.io_add_watch(sys.stdin, GLib.IO_IN | GLib.IO_HUP, command)
    Gtk.main()


def _owner():
    Gtk, Gdk, GLib = _gtk()
    sys.path.insert(0, str(ROOT / "src" / "loud_dictation"))
    from dictation_clipboard import ClipboardGuard, GtkX11Clipboard

    def line(process, timeout=4.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            while GLib.MainContext.default().pending():
                GLib.MainContext.default().iteration(False)
            if select.select([process.stdout], [], [], 0.01)[0]:
                result = process.stdout.readline()
                if not result:
                    raise RuntimeError("test consumer exited")
                return result.strip()
        raise RuntimeError("isolated consumer did not respond")

    def send(process, selection):
        process.stdin.write(selection + "\n")
        process.stdin.flush()

    consumers = []
    guard = None
    try:
        for _ in range(2):
            child = subprocess.Popen(
                [sys.executable, "-B", str(FILE), "--consumer"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            )
            consumers.append(child)
        target, observer = consumers
        target_xid, observer_xid = int(line(target)), int(line(observer))
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        primary = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
        old_clip, old_primary = "https://example.invalid/old", "synthetic original PRIMARY"
        clipboard.set_text(old_clip, -1)
        primary.set_text(old_primary, -1)
        guard = ClipboardGuard(GtkX11Clipboard(Gtk, Gdk, GLib))
        clients = guard.target_clients(target_xid)
        assert clients and clients != guard.target_clients(observer_xid)

        def prepare(text):
            assert guard.prepare(text, clients=clients), guard.reason
            assert guard.verify_and_arm(text, clients), guard.reason
            assert guard.owns_pending()
            guard.mark_dispatched()  # target conversion below represents the paste

        # Consecutive segments use different owners; the consumer receives the
        # correct content each time, and the user's hypothetical old URL is
        # restored only after observed successful reads.
        for text in ("first synthetic segment", "second synthetic segment"):
            prepare(text)
            send(target, "C")
            assert guard.wait_consumed(), "target selection request was not acknowledged"
            assert json.loads(line(target)) == text
            guard.restore()
        send(target, "C")
        assert json.loads(line(target)) == old_clip
        send(target, "P")
        assert json.loads(line(target)) == old_primary

        # A browser may cache our candidate before the keyboard event.
        assert guard.prepare("prefetch candidate", clients=clients), guard.reason
        send(target, "C")
        assert json.loads(line(target)) == "prefetch candidate"
        assert guard.receipt_counts()["prefetch_reads"] > 0
        assert guard.verify_and_arm("prefetch candidate", clients), guard.reason
        guard.mark_dispatched()
        assert guard.wait_consumed(), "legitimate pre-key target receipt was lost"
        assert guard.receipt_counts()["post_reads"] == 0
        guard.restore()

        for command in ("S", "H"):
            text = "synthetic alternate client " + command
            prepare(text)
            send(target, command)
            assert guard.wait_consumed(), "same-process/child alternate client was not recognized"
            response = json.loads(line(target))
            assert response["text"] == text
            assert guard.target_clients(response["xid"]).ranges != clients.ranges
            assert guard.receipt_counts()["process_reads"] > 0
            guard.restore()

        # The unrelated observer may read clipboard data, but it must not count
        # as delivery to our designated target, unblock new content, or cause
        # rollback to the old URL.
        prepare("delayed synthetic segment")
        send(observer, "C")
        assert json.loads(line(observer)) == "delayed synthetic segment"
        assert not guard.wait_consumed()
        generation = guard.generation
        owner_xid = guard.backend.owner(Gdk.SELECTION_CLIPBOARD)
        assert not guard.prepare("too early")
        assert guard.reason == "clipboard_previous_unconfirmed"
        assert guard.backend.owner(Gdk.SELECTION_CLIPBOARD) == owner_xid
        send(target, "P")
        assert guard.wait_consumed()
        assert json.loads(line(target)) == "delayed synthetic segment"
        assert not guard.settle_late(generation)
        send(target, "C")
        assert json.loads(line(target)) == old_clip

        # The production application's batch-delivery hook and actual PRIVATE
        # XTest Shift+Insert, after a synthetic five-second model wait. Do not
        # create a lease until the complete final pair is ready.
        from test_dictation import app as application_fixture
        import dictation as d
        application = application_fixture()
        application.session = d.Session(target_xid)
        application._clipboard_guard = guard
        send(target, "F")
        assert line(target) == "focused"
        controller = d.X11Controller()
        try:
            # No window manager in private Xvfb; use the known test window.
            controller.active_window = lambda: target_xid
            application.x11 = controller
            application.session.focus = controller.focus()
            time.sleep(5)
            assert guard.backend.owner(Gdk.SELECTION_CLIPBOARD) != 0 and not guard.pending
            parts = ["第一段合成句。", "第二段合成句。"]
            outcome = {}
            done = threading.Event()
            application._deliver_utterance_batch(application.session, parts, outcome, done)
            assert done.is_set() and outcome["state"] == "sent", outcome
            assert application.session.recognized == parts
            assert json.loads(line(target)) == {"entry": "".join(parts)}
            send(target, "C")
            assert json.loads(line(target)) == old_clip

            # Both selections have non-text contents. The opt-in STOP mode
            # must still deliver the long transcript once to a real GTK entry.
            from gi.repository import GdkPixbuf
            bitmap = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 4, 4)
            bitmap.fill(0x445566ff)
            clipboard.set_image(bitmap)
            primary.set_image(bitmap)
            assert clipboard.wait_is_image_available() and primary.wait_is_image_available()
            session = application.session = d.Session(target_xid, focus=controller.focus(),
                                                      segment_mode="batch", batch_delivery="paste")
            long_text = "请检查模型和服务，保留端口 1235。" * 48
            outcome = {}
            application._deliver_segment(session, long_text, outcome, threading.Event())
            assert outcome["state"] == "attempted", outcome
            assert json.loads(line(target)) == {"entry": "".join(parts) + long_text}
            for code in ("C", "P"):
                send(target, code)
                assert json.loads(line(target)) == long_text

            # With no AT-SPI field identity, require a real read by the
            # focused X11 client before emitting a single Return.
            from unittest.mock import Mock
            application.prefs = Mock()
            application.prefs.get.return_value = {"wake_word": {"auto_enter": True},
                                                  "llm_polish": {"enabled": True}}
            session.auto_enter = session.wake_stop_triggered = True
            final = "最后的润色稿。"
            assert application._paste_session_text(final, target_xid)
            expected = "".join(parts) + long_text + final
            assert json.loads(line(target)) == {"entry": expected}
            assert json.loads(line(target)) == {"enter": expected}
            assert session.enter_status == "sent"
        finally:
            controller.close()
    finally:
        if guard:
            guard.restore()
        for child in consumers:
            try:
                send(child, "Q")
                child.wait(timeout=2)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                child.kill()
                child.wait(timeout=2)


def test_private_xvfb_real_selection_requester_and_consecutive_segments():
    xvfb = shutil.which("Xvfb")
    if not xvfb:
        pytest.skip("Xvfb not installed; no real X11 selection test on this host")
    read_fd, write_fd = os.pipe()
    server = None
    try:
        server = subprocess.Popen(
            [xvfb, "-displayfd", str(write_fd), "-screen", "0", "800x600x24", "-nolisten", "tcp", "-ac"],
            pass_fds=(write_fd,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        os.close(write_fd)
        write_fd = -1
        if not select.select([read_fd], [], [], 8)[0]:
            raise RuntimeError("privately launched Xvfb timed out")
        number = os.read(read_fd, 32).decode().strip()
        assert number.isdigit()
        display = ":" + number
        env = os.environ.copy()
        for name in ("WAYLAND_DISPLAY", "XAUTHORITY", "BROADWAY_DISPLAY",
                     "DBUS_SESSION_BUS_ADDRESS", "IBUS_ADDRESS", "QT_IM_MODULE"):
            env.pop(name, None)
        env.update(DISPLAY=display, SLASH_TEST_ISOLATED_DISPLAY=display, GDK_BACKEND="x11",
                   GTK_IM_MODULE="gtk-im-context-simple", NO_AT_BRIDGE="1",
                   PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, "-B", str(FILE), "--owner"],
                       env=env, cwd=ROOT, check=True, timeout=35)
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=3)


if __name__ == "__main__":
    if sys.argv[1:] == ["--consumer"]:
        _consumer()
    elif sys.argv[1:] == ["--owner"]:
        _owner()
    else:
        raise SystemExit("reserved for the private Xvfb test")
