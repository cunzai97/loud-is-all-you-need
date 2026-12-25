"""Offline tests. No real keyboard, audio device, LLM, or ASR service."""

from pathlib import Path
from types import SimpleNamespace as NS
import queue
import threading
import time
from unittest.mock import Mock

import pytest
import dictation as d
import dictation_devices as gpu
import dictation_polish as p


@pytest.mark.parametrize(
    "text,expected",
    [
        ("然后的话，如果都不够，然后才才会回。退为 CPU 吗？", "如果都不够，然后才会回退为 CPU 吗？"),
        ("七九零零叉一叉", "7900 XTX"),
        ("7900 X T X", "7900 XTX"),
        ("七九零零叉踢叉", "7900 XTX"),
        ("7900 XT", "7900 XT"),
        ("7900 XTX", "7900 XTX"),
        ("V 一百", "V100"),
        ("我我我觉得我觉得没。没啥问题", "我觉得没啥问题"),
        ("请看前文的第一个组件", "请看前文的第一个组件"),
        ("刚才才知道，看看，想想，试试。", "刚才才知道，看看，想想，试试。"),
        ("端口 1235，不要用 1236。", "端口 1235，不要用 1236。"),
        ("这个这个项目，呃，先先把模型模型加载。", "这个项目，先把模型加载。"),
    ],
)
def test_cleanup(text, expected):
    assert p.normalize_dictation(text) == expected
    assert p.normalize_dictation(expected) == expected


@pytest.mark.parametrize(
    "a,b",
    [
        ("保留 1235，不要修改 app.ts。", "改成 1236，修改 app.py。"),
        ("不要改前端，改后端。", "不要改后端，改前端。"),
        ("使用 --force", "使用 force"),
        ("使用 7900 XTX", "使用 7900 XT"),
        ("打开 src/App.tsx", "打开 src/app.tsx"),
        ("先别提交", "先提交"),
        ("打开页面", "打开页面\n继续"),
    ],
)
def test_guard(a, b):
    assert not p.safe_polish(a, b)


def test_dictionary(tmp_path):
    store = p.PrefsStore(tmp_path / "prefs.json")
    store.remember("扣得克斯", "Codex")
    prefs = p.PrefsStore(store.path).get()
    assert p.apply_correction_rules("使用扣得克斯", prefs["correction_rules"]) == "使用Codex"
    assert p.select_terms(prefs, "Qoder")[0] == "Codex"
    assert all(p.is_coding(w) for w in ["google-chrome", "qoder-cn", "ChatGPT", "Code"])
    assert (
        p.select_terms({"project_hotwords": {"myproj": ["AppRouter"]}}, "Code", title="MyProj")[0]
        == "AppRouter"
    )
    assert p.echoes_terms("React, Vue, Vite, pnpm", ["React", "Vue", "Vite", "pnpm"])


def test_failover(monkeypatch):
    llm = p.LLMPolisher()
    cfg = {
        "enabled": True,
        "models": [
            {"name": "local", "base_url": "http://localhost:1235"},
            {"name": "cloud", "base_url": "http://localhost:8791"},
        ],
    }
    calls = []

    def fake(text, entry, *args, **kw):
        calls.append(entry["name"])
        if entry["name"] == "local":
            raise ConnectionError("offline")
        return text + "。"

    monkeypatch.setattr(llm, "_polish_one", fake)
    llm._probing.add(llm._entry_key(cfg["models"][0]))
    assert llm.polish("用 V100", cfg, []) == ("用 V100。", "ok")
    assert calls == ["local", "cloud"]


def test_device_choices(monkeypatch):
    monkeypatch.setattr(gpu, "rocm_site", lambda: Path("/tmp"))
    for amd, nv, expected in [
        (7000, 9000, ["rocm", "cuda", "cpu"]),
        (6000, 8000, ["cuda", "cpu"]),
        (1500, 2000, ["cpu"]),
        (7000, 1200, ["rocm", "cpu"]),
    ]:
        assert gpu.candidates("auto", {"rocm": amd, "cuda": nv}) == expected
    assert gpu.candidates("auto", {"rocm": 8500, "cuda": 500}, "cuda") == ["rocm", "cuda", "cpu"]
    monkeypatch.setattr(gpu, "rocm_site", lambda: None)
    assert gpu.candidates("auto", {"rocm": 20000, "cuda": 8000}) == ["cuda", "cpu"]


def test_reprobe_and_retry(monkeypatch):
    a = d.ASRClient(Path("/tmp/demo"), 18793)
    free = {"rocm": 9000, "cuda": 8000}
    monkeypatch.setattr(gpu, "rocm_site", lambda: Path("/tmp"))
    monkeypatch.setattr(d, "free_mib", lambda: free)
    attempts = []

    def launch():
        attempts.append(a.device)
        a.process = Mock(pid=100)
        a.process.poll.return_value = None

    def info():
        return dict(pid=100, instance=a.instance, model=str(a.model_path), loaded=True, backend=a.device)

    def decode(pcm, ctx):
        assert pcm == b"original"
        if a.device != "cpu":
            raise RuntimeError("out of memory")
        return "保留音频重试"

    monkeypatch.setattr(a, "_start_worker", launch)
    monkeypatch.setattr(a, "health", info)
    monkeypatch.setattr(a, "_load", lambda device: info())
    monkeypatch.setattr(a, "_decode", decode)
    assert a.transcribe(b"original") == "保留音频重试"
    assert attempts == ["rocm", "cuda", "cpu"]
    assert a.ensure_ready(new_session=True)["backend"] == "rocm"
    assert not a._matches({**info(), "model": "/tmp/wrong"})
    assert not a._owned({**info(), "instance": "other"})
    a.close()
    assert a.process is None


@pytest.mark.parametrize("ms", [800, 1200, 3000])
def test_no_overlap(ms):
    seg = d.SpeechSegmenter(ms)
    outputs = []
    for n, tag in [(50, 1), (ms // 20, 0), (50, 2), (13, 0)]:
        for _ in range(n):
            out = seg.feed(bytes([tag]) * d.FRAME_BYTES, tag != 0)
            if out:
                outputs.append(out)
    outputs.append(seg.flush(final=True))
    assert len(outputs) == 2
    assert outputs[0].count(b"\1") == 50 * d.FRAME_BYTES
    assert b"\1" not in outputs[1]
    assert outputs[1].count(b"\2") == 50 * d.FRAME_BYTES


def test_no_prepress_or_impulse():
    q = queue.Queue()
    rec = d.AudioRecorder(q)
    rec.process = Mock()
    rec.process.poll.return_value = None
    for _ in range(40):
        rec._handle_frame(bytes(d.FRAME_BYTES), True, 0.5)
    rec.start(d.Session(11))
    for i in range(15):
        rec._handle_frame(bytes(d.FRAME_BYTES), i == 1, 0.2)
    rec.stop_session()
    assert q.empty()


def app():
    a = d.DictationApplication.__new__(d.DictationApplication)
    a.session = d.Session(11)
    a.closed = False
    a.banner = Mock()
    a.x11 = Mock()
    a.x11.active_window.return_value = 11
    a._clip_restore = {}
    a.last_text = a.pending_text = ""
    a.session_active = False
    a.delivered_count = 0
    a.bubble = Mock()
    return a


def test_focus(monkeypatch):
    x = d.X11Controller.__new__(d.X11Controller)
    x.active_window = lambda: 22
    spy = Mock()
    monkeypatch.setattr(d, "XTEST", spy)
    assert not x.paste(11)
    assert not spy.XTestFakeKeyEvent.called


def test_cancel_old_and_accounting():
    a = app()
    a._paste_text = Mock(return_value=False)
    event = threading.Event()
    state = {}
    a._deliver_segment(a.session, "文字", state, event)
    assert event.is_set() and state["state"] == "saved" and a.delivered_count == 0
    assert a.pending_text == "文字"
    old = a.session
    a.session = d.Session(22)
    a._finish_banner_and_idle(old)
    assert not a.banner.hide_banner.called
    old.cancelled.set()
    a._deliver_segment(old, "不要提交", {}, event)
    assert a.pending_text == "文字"
    a.session.edited.set()
    a._deliver_segment(a.session, "暂存", {}, event)
    assert a._paste_text.call_count == 1


def test_clipboard_restore(monkeypatch):
    class Clip:
        def __init__(self, text):
            self.text = text

        def wait_for_text(self):
            return self.text

        def set_text(self, t, n):
            self.text = t

        def store(self):
            pass

    a = app()
    clips = {"c": Clip("original"), "p": Clip("selected")}
    jobs = []
    monkeypatch.setattr(d, "Gtk", NS(Clipboard=clips))
    monkeypatch.setattr(d, "Gdk", NS(SELECTION_CLIPBOARD="c", SELECTION_PRIMARY="p"))
    monkeypatch.setattr(d, "GLib", NS(timeout_add=lambda ms, f, *args: jobs.append((f, args))))
    for msg in ["first", "second"]:
        assert a._paste_text(msg, 11)
    for f, args in jobs:
        f(*args)
    assert [c.text for c in clips.values()] == ["original", "selected"]


def test_timeout_does_not_undo():
    a = app()
    a._polish_slots = threading.BoundedSemaphore(1)

    def slow(*args, **kwargs):
        time.sleep(0.05)
        return "迟到的结果", "ok"

    a.polisher = NS(polish=slow)
    out = a._polish_once(a.session, "原文", {"enabled": True, "wait_ms": 5}, [], "Code")
    assert out[:2] == ("原文", "timeout")
    time.sleep(0.07)
    assert not a.x11.mock_calls


def test_idle_shutdown(monkeypatch):
    a = app()
    a.asr_idle_seconds = 60
    a.asr_ready = True
    a.last_asr_activity = time.monotonic() - 65
    a._asr_warming = False
    a._pending_stop_active = False
    a.asr_lock = threading.Lock()
    a.segments = queue.Queue()
    a.asr = Mock()
    a.hotkey_label = "Ctrl+Alt"
    monkeypatch.setattr(d, "GLib", Mock())
    a.segments.put("busy")
    a._unload_asr_if_idle()
    assert not a.asr.shutdown.called
    a.segments.get()
    a.segments.task_done()
    a._unload_asr_if_idle()
    a.asr.shutdown.assert_called_once()
    assert not a.asr_ready


def test_whole_session(monkeypatch):
    a = app()
    a.asr = Mock()
    a.asr.transcribe.side_effect = ["优先使用七九零零叉一叉。", "然后才才会回。退为 CPU。", "前文。"]
    a.asr_lock = threading.Lock()
    a.x11.window_class.return_value = "qoder-cn"
    a.prefs = Mock()
    a.prefs.get.return_value = p.DEFAULT_PREFS
    a._paste_text = Mock(return_value=True)
    a.segments = queue.Queue()
    for session in [a.session, a.session, d.Session(22)]:
        a.segments.put((b"pcm", session))
    results = []

    def log(*args, **kwargs):
        results.append((args[1], kwargs["delivery"]))
        if len(results) == 3:
            a.closed = True

    monkeypatch.setattr(d, "GLib", NS(idle_add=lambda f, *args: f(*args)))
    monkeypatch.setattr(d, "append_history", log)
    a._transcribe_loop()
    assert results == [
        ("优先使用7900 XTX。", "sent"),
        ("然后才会回退为 CPU。", "sent"),
        ("前文。", "saved"),
    ]
    assert a.segments.unfinished_tasks == 0
    calls = a.asr.transcribe.call_args_list
    assert "优先使用" in calls[1].kwargs["context_text"]
    assert "优先使用" not in calls[2].kwargs["context_text"]


def test_max_cut_tail():
    s = d.SpeechSegmenter()
    for _ in range(1250):
        s.feed(bytes(d.FRAME_BYTES), True)
    for _ in range(5):
        s.feed(bytes(d.FRAME_BYTES), True)
    assert len(s.flush(final=True)) == 5 * d.FRAME_BYTES
