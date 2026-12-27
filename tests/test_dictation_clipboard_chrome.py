"""Opt-in end-to-end Chrome test. Must run in a new network namespace.

Example: unshare --user --map-current-user --net --keep-caps sh -c '
  ip link set lo up
  SLASH_TEST_CHROME_ISOLATED=1 pytest -q tests/test_dictation_clipboard_chrome.py
'

Starts a private Xvfb and an entirely new Chrome profile. No user Desktop,
browser profile, model, microphone, clipboard or remote website is accessed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

import pytest

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent


def _network_is_private():
    interfaces = {line.split(":", 1)[0].strip()
                  for line in Path("/proc/net/dev").read_text().splitlines()[2:]
                  if ":" in line}
    return interfaces == {"lo"}


def _stop(process, group=False):
    if process is None:
        return
    try:
        if group:
            os.killpg(process.pid, signal.SIGTERM)
        elif process.poll() is None:
            process.terminate()
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)


def _owner(profile_root):
    from websockets.sync.client import connect
    from unittest.mock import Mock
    if not _network_is_private():
        raise RuntimeError("refusing Chrome test outside a loopback-only namespace")
    xvfb, chrome_path = shutil.which("Xvfb"), shutil.which("google-chrome")
    assert xvfb and chrome_path
    p = Path(profile_root)
    # Chrome's AF_UNIX SingletonSocket has a strict path-length limit. Keep
    # only its small temporary runtime in a short, private directory.
    with tempfile.TemporaryDirectory(prefix="slx-") as short:
        q = Path(short)
        for name in ("home", "config", "data", "profile"):
            (p / name).mkdir(mode=0o700)
        (q / "run").mkdir(mode=0o700)
        page = p / "test.html"
        page.write_text('''<!doctype html><title>Slash Synthetic Chrome</title>
<div id="edit" contenteditable="true" style="width:700px;height:200px;border:1px solid"></div>
<input id="other"><script>window.pastes=[];
window.enters=[];
window.undos=0;
document.addEventListener("keydown", e=>{
  if(e.ctrlKey && e.key.toLowerCase()==="z")window.undos++;
  if(e.key==="Enter"){e.preventDefault();enters.push([e.target.id,e.target.textContent]);}
});
window.clicks=window.wheels=0;
document.getElementById("edit").addEventListener("click",()=>window.clicks++);
document.getElementById("edit").addEventListener("wheel",()=>window.wheels++);
document.getElementById("edit").addEventListener("paste",e=>pastes.push(e.clipboardData.getData("text/plain")));
</script>''', encoding="utf-8")
        read_fd, write_fd = os.pipe()
        server = subprocess.Popen([xvfb, "-displayfd", str(write_fd), "-screen", "0",
                                   "1000x800x24", "-nolisten", "tcp", "-ac"],
                                  pass_fds=(write_fd,), stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL)
        os.close(write_fd)
        chrome = guard = controller = bus = tracker = None
        try:
            assert select.select([read_fd], [], [], 8)[0]
            number = os.read(read_fd, 32).decode().strip()
            assert number.isdigit()
            env = dict(os.environ, DISPLAY=":" + number, GDK_BACKEND="x11",
                       GTK_IM_MODULE="gtk-im-context-simple", HOME=str(p / "home"),
                       XDG_CONFIG_HOME=str(p / "config"), XDG_DATA_HOME=str(p / "data"),
                       XDG_RUNTIME_DIR=str(q / "run"), TMPDIR=str(q),
                       DBUS_SESSION_BUS_ADDRESS="unix:path=" + str(q / "run" / "no-bus"),
                       NO_AT_BRIDGE="1", PYTHONDONTWRITEBYTECODE="1")
            for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                        "ALL_PROXY", "WAYLAND_DISPLAY", "XAUTHORITY", "IBUS_ADDRESS"):
                env.pop(key, None)
            # Use a fresh accessibility bus too. Never connect to the desktop.
            env.pop("AT_SPI_BUS_ADDRESS", None)
            env.pop("NO_AT_BRIDGE", None)
            bus = subprocess.Popen(["dbus-daemon", "--session", "--nofork", "--print-address=1"],
                                   env=env, stdout=subprocess.PIPE, text=True, start_new_session=True)
            env["DBUS_SESSION_BUS_ADDRESS"] = bus.stdout.readline().strip()
            assert env["DBUS_SESSION_BUS_ADDRESS"]
            # Enable accessibility only in this disposable D-Bus session.
            subprocess.run(["gdbus", "call", "--session", "--dest", "org.a11y.Bus",
                            "--object-path", "/org/a11y/bus", "--method", "org.freedesktop.DBus.Properties.Set",
                            "org.a11y.Status", "ScreenReaderEnabled", "<true>"], env=env, check=True)
            # GTK must be imported only after the *new* display is installed.
            os.environ.clear()
            os.environ.update(env)
            log = p / "chrome.log"
            with log.open("wb") as out:
                chrome = subprocess.Popen([
                    chrome_path, "--user-data-dir=" + str(p / "profile"),
                    "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1",
                    "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
                    "--disable-sync", "--disable-extensions", "--disable-component-update",
                    "--disable-default-apps", "--disable-gpu", "--disable-dev-shm-usage",
                    "--disable-breakpad", "--password-store=basic", "--ozone-platform=x11",
                    "--force-renderer-accessibility=complete", "--no-proxy-server", page.as_uri(),
                ], env=env, stdout=out, stderr=out, start_new_session=True)
            port_file = p / "profile" / "DevToolsActivePort"
            deadline = time.monotonic() + 20
            while not port_file.exists() and chrome.poll() is None and time.monotonic() < deadline:
                time.sleep(.1)
            assert port_file.exists(), "Chrome with its normal sandbox could not launch"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            port = int(port_file.read_text().splitlines()[0])
            targets = json.loads(opener.open(f"http://127.0.0.1:{port}/json/list", timeout=3).read())
            tab = next(t for t in targets if t.get("type") == "page")
            with connect(tab["webSocketDebuggerUrl"], open_timeout=3, close_timeout=1) as ws:
                request_id = 0

                def js(expression):
                    nonlocal request_id
                    request_id += 1
                    ws.send(json.dumps(dict(id=request_id, method="Runtime.evaluate",
                                            params=dict(expression=expression, returnByValue=True))))
                    while True:
                        data = json.loads(ws.recv(timeout=3))
                        if data.get("id") == request_id:
                            return data["result"]["result"].get("value")

                until = time.monotonic() + 8
                while js("document.title") != "Slash Synthetic Chrome" and time.monotonic() < until:
                    time.sleep(.1)
                assert js("document.title") == "Slash Synthetic Chrome"
                for _ in range(20):
                    search = subprocess.run(["xdotool", "search", "--onlyvisible", "--name",
                                             "Slash Synthetic Chrome"], env=env, capture_output=True, text=True)
                    if search.returncode == 0 and search.stdout.strip():
                        break
                    time.sleep(.1)
                xid = int(search.stdout.splitlines()[-1])
                subprocess.run(["xdotool", "windowfocus", "--sync", str(xid)],
                               env=env, check=True, timeout=3)

                def focus():
                    assert js('document.getElementById("edit").textContent="";window.pastes=[];'
                              'document.getElementById("edit").focus();document.activeElement.id') == "edit"

                focus()
                import gi
                gi.require_version("Gtk", "3.0")
                gi.require_version("Gdk", "3.0")
                from gi.repository import Gtk, Gdk, GLib
                sys.path.insert(0, str(ROOT / "src" / "loud_dictation"))
                sys.path.insert(0, str(FILE.parent))
                from dictation_clipboard import ClipboardGuard, GtkX11Clipboard
                from dictation_batch import BatchSession, Piece, Result, join_text
                import dictation as d
                from test_dictation import app as app_fixture
                controller = d.X11Controller()
                controller.active_window = lambda: xid
                clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
                primary = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
                old = "https://example.invalid/OLD"
                clip.set_text(old, -1)
                primary.set_text("old primary", -1)
                guard = ClipboardGuard(GtkX11Clipboard(Gtk, Gdk, GLib))
                a = app_fixture()
                del a._write_clipboard
                a.field_focus = tracker = d.FieldFocus()
                a.x11 = controller
                a._clipboard_guard = guard
                a._init_batch_runtime()
                a._on_session_finished = Mock(return_value=False)
                a.prefs = Mock()
                a.prefs.get.return_value = {"persist_text_history": False}
                a.corpus = Mock()

                def pump(seconds=1.25):
                    end = time.monotonic() + seconds
                    while time.monotonic() < end:
                        for _ in range(64):
                            if not GLib.MainContext.default().pending():
                                break
                            GLib.MainContext.default().iteration(False)
                        time.sleep(.005)

                def dom():
                    return js('({text:document.getElementById("edit").textContent,pastes:window.pastes})')

                def session(words, threshold=80, delay=0, focus_changed=False, cancel=False, delivery="session"):
                    b = BatchSession(threshold)
                    s = d.Session(xid, segment_mode="batch", batch=b, batch_delivery=delivery)
                    s.focus = controller.focus()
                    s.batch_cfg = {}
                    a.session = s
                    a._on_session_finished.reset_mock()
                    a._batch_register(s)
                    jobs = []
                    for i, word in enumerate(words, 1):
                        jobs.extend(b.add(Piece(i, word, word)))
                    jobs.extend(b.seal())
                    for job in jobs:
                        b.resolve(Result(job, job.local, "ok"))
                    results = b.take_ready()
                    assert results
                    body = join_text(r.text for r in results)
                    if delay:
                        time.sleep(delay)
                    if focus_changed:
                        controller.active_window = lambda: 0
                    if cancel:
                        s.cancelled.set()
                    a._deliver_batch_session(s, results)
                    controller.active_window = lambda: xid
                    pump()
                    return s, body, len(results)

                one, expected, n = session(["第一段合成。", "第二段合成。"], delay=5)
                first = dom()
                print("short", one.batch_delivery_state, "batches", n,
                      "DOM exact", first == {"text": expected, "pastes": [expected]},
                      "old URL occurrences", first["text"].count(old), flush=True)
                assert one.batch_delivery_state == "attempted"
                assert first == {"text": expected, "pastes": [expected]}
                assert not one.unsent_parts and guard.persistent and guard.owns_pending()
                assert guard.pending[Gdk.SELECTION_CLIPBOARD].lease.text == expected

                focus()
                words = ["甲" + "检查合成文本边界。" * 13, "乙" + "批量候选保持原序。" * 13,
                         "丙" + "验证全文唯一一次。" * 13, "丁" + "不要重复旧剪贴板。" * 13]
                two, expected2, n2 = session(words)
                second = dom()
                print("long", two.batch_delivery_state, "batches", n2,
                      "DOM exact", second == {"text": expected2, "pastes": [expected2]},
                      "chars", len(second["text"]), "events", len(second["pastes"]), flush=True)
                assert n2 >= 2 and two.batch_delivery_state == "attempted"
                assert second == {"text": expected2, "pastes": [expected2]}
                assert not two.unsent_parts and guard.owns_pending()

                clip.set_text("USER-NEW", -1)
                guard.restore()
                assert clip.wait_for_text() == "USER-NEW" and primary.wait_for_text() == "old primary"
                print("manual restore respects newer user copy", True, flush=True)

                focus()
                three, expected3, _ = session(["焦点已经改变。"], focus_changed=True)
                assert three.batch_delivery_state == "saved" and three.unsent_parts == [expected3]
                assert dom() == {"text": "", "pastes": []}
                assert clip.wait_for_text() == expected3 and primary.wait_for_text() == "old primary"
                print("window changed: copied without pasting", True, flush=True)

                js('document.getElementById("other").focus()')
                pump(.5)
                focus()
                pump(.5)
                s = a.session = d.Session(xid, focus=controller.focus(), field_id=tracker.current)
                assert s.field_id, "no field-level focus event"
                js('document.getElementById("other").focus()')
                pump(.4)
                assert controller.focus() == s.focus and tracker.current != s.field_id and tracker.current
                result = {}
                a._deliver_segment(s, "同窗换框", result, d.threading.Event())
                assert result == {"state": "saved", "reason": "focus_changed"}
                assert clip.wait_for_text() == "同窗换框" and js("other.value") == ""
                assert dom() == {"text": "", "pastes": []}
                print("same XID, different field: copied without paste", True, flush=True)

                rich = Gtk.Invisible.new_for_screen(Gdk.Display.get_default().get_default_screen())
                rich.realize()
                sel = Gdk.SELECTION_CLIPBOARD
                Gtk.selection_add_targets(rich, sel, [Gtk.TargetEntry.new("UTF8_STRING", 0, 0),
                                                      Gtk.TargetEntry.new("text/html", 0, 1)])
                reads = []

                def on_get(_w, data, info, _time):
                    reads.append(info)
                    data.set_text("rich synthetic source", -1)

                rich.connect("selection-get", on_get)
                Gtk.selection_owner_set_for_display(Gdk.Display.get_default(), rich, sel, Gdk.CURRENT_TIME)
                rich_owner = rich.get_window().get_xid()
                assert guard.backend.owner(sel) == rich_owner
                focus()
                four, expected4, _ = session(["富文本保护。"])
                assert four.batch_delivery_state == "saved" and four.unsent_parts == [expected4]
                assert guard.backend.owner(sel) == rich_owner and not reads
                assert dom() == {"text": "", "pastes": []}
                print("rich clipboard unchanged; no payload reads; no paste", True, flush=True)

                focus()
                priority, expected, _ = session(words, delivery="paste")
                assert priority.batch_delivery_state == "attempted"
                assert dom() == {"text": expected, "pastes": [expected]}
                assert not reads
                print("paste-first: rich owner replaced, long text exact, one event", True, flush=True)

                # Exercise the real keyboard watcher, XTest mouse buttons, GTK
                # clipboard and actual browser undo stack on the private display.
                def mouse_activity():
                    before = js("clicks+wheels")
                    y = js("outerHeight-innerHeight+80")
                    subprocess.run(["xdotool", "mousemove", "--window", str(xid), "70", str(y),
                                    "mousedown", "1", "sleep", "0.10", "mouseup", "1",
                                    "mousedown", "4", "sleep", "0.10", "mouseup", "4"],
                                   env=env, check=True, timeout=4)
                    pump(.15)
                    assert js("clicks+wheels") >= before + 2
                    assert js("document.activeElement.id") == "edit"

                for mode, typing in (("session", False), ("paste", False), ("paste", True)):
                    focus()
                    pump(.2)
                    assert tracker.current
                    b = BatchSession()
                    s = a.session = d.Session(xid, focus=controller.focus(), segment_mode="batch",
                                              batch=b, batch_delivery=mode, segment_counter=1, field_id=tracker.current)
                    a._batch_register(s)
                    a._start_input_watch(s)
                    pump(.1)
                    mouse_activity()
                    assert not s.edited.is_set()
                    draft = "检查这个项目"
                    b.add(Piece(1, draft, draft))
                    job = b.seal()[0]
                    if mode == "session":
                        b.resolve(Result(job, draft, "off"))
                    a._maybe_complete_batch(s)
                    pump(.45)
                    assert dom() == {"text": draft, "pastes": [draft]}, (mode, dom())
                    if mode == "paste":
                        mouse_activity()
                        assert not s.edited.is_set()
                        if typing:
                            subprocess.run(["xdotool", "keydown", "a", "sleep", "0.10", "keyup", "a"],
                                           env=env, check=True, timeout=4)
                            pump(.15)
                            assert s.edited.is_set()
                            before = dom()
                            assert "a" in before["text"]
                        edited = draft + "。"
                        a._late_batch_ready(s, Result(job, edited, "ok"))
                        pump(.6)
                        if typing:
                            assert dom() == before and clip.wait_for_text() == edited
                            print("keyboard edit preserved, late polish copied", True, flush=True)
                        else:
                            assert dom() == {"text": edited, "pastes": [draft, edited]}, dom()
                            assert a._history_texts()[0] == edited
                    assert s.watch_stop.is_set()
                    print(mode, "click + wheel, focus retained, exact browser text", True, flush=True)

                for case in ("accepted", "rejected", "changed", "selection", "second_rejected"):
                    focus()
                    js('document.execCommand("insertText",false,"已有内容")')
                    if case == "rejected":
                        js('edit.addEventListener("paste", e=>e.preventDefault(),{once:true}); true')
                    pump(.25)
                    b = BatchSession()
                    s = a.session = d.Session(xid, focus=controller.focus(), field_id=tracker.current,
                                              segment_mode="batch", batch=b, batch_delivery="paste",
                                              segment_counter=1)
                    a._batch_register(s)
                    a._start_input_watch(s)
                    draft, revised = "插入的初稿", "修改后的稿子。"
                    b.add(Piece(1, draft, draft))
                    job, = b.seal()
                    a._maybe_complete_batch(s)
                    pump(.45)
                    if case == "changed":
                        js('document.execCommand("insertText",false,"新增")')
                    elif case == "selection":
                        js('getSelection().setBaseAndExtent(edit.firstChild,0,edit.firstChild,2); true')
                    elif case == "second_rejected":
                        js('edit.addEventListener("paste", e=>e.preventDefault(),{once:true}); true')
                    pump(.25)
                    before = dom()
                    assert before["pastes"] == [draft], before
                    assert before["text"] == "已有内容" + ("" if case == "rejected" else draft) + (
                        "新增" if case == "changed" else ""), before
                    a._late_batch_ready(s, Result(job, revised, "ok"))
                    pump(.8)
                    if case == "accepted":
                        assert dom() == {"text": "已有内容" + revised, "pastes": [draft, revised]}, dom()
                        assert s.recognized == [revised]
                    else:
                        if case == "second_rejected":
                            before["pastes"].append(revised)
                        assert dom() == before and clip.wait_for_text() == revised, dom()
                        assert s.recognized == [draft]
                    assert js("undos") == 0 and s.draft_range is None
                    print("draft range", case, "no undo", flush=True)

                focus()
                pump(.2)
                b = BatchSession()
                s = a.session = d.Session(xid, focus=controller.focus(), field_id=tracker.current,
                                          segment_mode="batch", batch=b, batch_delivery="paste",
                                          segment_counter=1, auto_enter=True, wake_stop_triggered=True,
                                          wake_stop_phrases=("好了小鱼",))
                a.prefs.get.return_value.update(wake_word={"auto_enter": True}, llm_polish={"enabled": True})
                a._batch_register(s)
                a._start_input_watch(s)
                assert s.field_id
                b.add(Piece(1, "这是初稿好了小玉", "这是初稿好了小玉"))
                job, = b.seal()
                a._maybe_complete_batch(s)
                pump(.3)
                assert dom() == {"text": "", "pastes": []} and js("enters") == []
                final = "这是润色后的文稿。"
                b.resolve(Result(job, final, "ok"))
                a._maybe_complete_batch(s)
                pump(.6)
                print("voice STOP", guard.receipt_counts(), dom(), js("enters"), flush=True)
                assert dom() == {"text": final, "pastes": [final]}
                assert js("enters") == [["edit", final]] and s.enter_status == "sent"

                # A page may read the clipboard and then reject the paste.
                # Sending Enter here could submit a pre-existing draft.
                js('edit.textContent="已有文字"; edit.addEventListener("paste",'
                   ' e=>e.preventDefault(),{once:true}); true')
                pump(.2)
                s = a.session = d.Session(xid, focus=controller.focus(), field_id=tracker.current,
                                          segment_mode="batch", batch_delivery="paste",
                                          auto_enter=True, wake_stop_triggered=True)
                assert s.field_id and a._paste_session_text("被网页拦截的文字", xid)
                pump(.3)
                assert dom() == {"text": "已有文字", "pastes": [final, "被网页拦截的文字"]}
                assert js("enters") == [["edit", final]] and s.enter_status == "skipped"
                print("rejected paste: existing text retained, no extra Enter", flush=True)

                focus()
                a._pending_stop_gen = 0
                a.recorder, a.segments = Mock(), Mock(unfinished_tasks=0)
                a.banner = d.StatusBanner(a)
                for action in ("Return", "KP_Enter", "wait", "voice", "escape", "edit", "long"):
                    focus()
                    js("window.enters=[]; true")
                    pump(.15)
                    b = BatchSession()
                    s = a.session = d.Session(xid, focus=controller.focus(), field_id=tracker.current,
                                              segment_mode="batch", batch=b, batch_delivery="preview",
                                              segment_counter=1, auto_enter=True,
                                              wake_stop_triggered=action in ("Return", "voice"),
                                              wake_stop_phrases=("好了小鱼",))
                    a._batch_register(s)
                    a._start_input_watch(s)
                    if action in ("Return", "wait"):
                        s.field_id = None  # No AT-SPI field identity or editable selection API.
                    raw = "待选原稿" + ("好了小鱼" if s.wake_stop_triggered else "")
                    if action == "long":
                        raw += "测试中英文换行与显示。Preview " * 26 + "结束。"
                    jobs = b.add(Piece(1, raw, raw))
                    job, = jobs + b.seal()
                    a._maybe_complete_batch(s)
                    pump(.22)
                    assert s.preview_grab and "待选原稿" in a.banner.preview, a.banner.preview
                    assert "好了小鱼" not in a.banner.preview
                    assert a.banner.get_visible() and a.banner.mode == "preview"
                    assert controller.focus() == s.focus
                    if action == "long":
                        width, height = a.banner.get_size()
                        assert 500 <= width <= 720 and 130 <= height <= 450, (width, height)
                    assert dom() == {"text": "", "pastes": []}
                    def key(name):
                        subprocess.run(["xdotool", "keydown", name, "sleep", "0.08", "keyup", name],
                                       env=env, check=True, timeout=3)
                        pump(.2)
                    if action in ("Return", "KP_Enter", "long"):
                        key(action if action != "long" else "Return")
                        chosen = raw if action == "long" else "待选原稿"
                        assert dom() == {"text": chosen, "pastes": [chosen]}, dom()
                        assert js("enters") == [] and not s.edited.is_set()
                        assert not b.resolve(Result(job, "迟到的文字", "ok"))
                        a._maybe_complete_batch(s)
                        key("Return")
                        assert js("enters") == [["edit", chosen]] and dom()["pastes"] == [chosen]
                    elif action == "escape":
                        a.cancel_recording()
                        pump(.12)
                        assert not b.resolve(Result(job, "不能粘贴", "ok"))
                        key("Return")
                        assert js("enters") == [["edit", ""]] and dom()["pastes"] == []
                    else:
                        if action == "edit":
                            key("a")
                        assert b.resolve(Result(job, final, "ok"))
                        a._maybe_complete_batch(s)
                        pump(.5)
                        if action == "edit":
                            assert dom() == {"text": "a", "pastes": []} and clip.wait_for_text() == final
                        else:
                            assert dom() == {"text": final, "pastes": [final]}, dom()
                        assert js("enters") == ([["edit", final]] if action == "voice" else [])
                    assert s.preview_grab is None and js("undos") == 0
                    print("preview OK", action, flush=True)

                focus()
                a.banner.destroy()
                a.banner = Mock()
                five, _, _ = session(["已经取消。"], cancel=True)
                assert js("pastes.length") == 0 and not five.recognized
                print("cancel: no paste", True, flush=True)
        finally:
            if tracker:
                tracker.close()
            if guard:
                guard.leave_current()
            if controller:
                controller.close()
            _stop(chrome, group=True)
            os.close(read_fd)
            _stop(bus, group=True)
            _stop(server)


def test_isolated_chrome_stop_delivery(tmp_path):
    if os.getenv("SLASH_TEST_CHROME_ISOLATED") != "1":
        pytest.skip("opt-in Chrome test requires an isolated network namespace")
    assert _network_is_private(), "do not use a normal network namespace"
    if not (shutil.which("google-chrome") and shutil.which("Xvfb") and shutil.which("xdotool")):
        pytest.skip("isolated Chrome, Xvfb or xdotool unavailable")
    subprocess.run([sys.executable, "-u", "-B", str(FILE), "--owner", str(tmp_path)],
                   cwd=ROOT, check=True, timeout=70)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--owner":
        _owner(sys.argv[2])
    else:
        raise SystemExit("reserved for the opt-in private Chrome test")
