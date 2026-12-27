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
        ("这里完整描述需求。", ""),
        ("这里完整描述需求。", "   "),
        ("这里完整描述需求。", None),
    ],
)
def test_guard(a, b):
    assert not p.safe_polish(a, b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("然后，Read Me是整个英文版吧？", "然后，README是整个英文版吧？"),
        ("不要打乱说话原本的那个，语言结构啊", "不要打乱原本的语言结构"),
        ("在ReadMe里面说一下", "在 README.md 里说明一下"),
    ],
)
def test_guard_trusts_llm_output(a, b):
    assert p.safe_polish(a, b)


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


def test_literal_corrections_are_personal_and_persist_across_reloads(tmp_path):
    store = p.PrefsStore(tmp_path / "prefs.json")
    assert not store.get()["correction_rules"]
    for text in ("我想学习绘画。", "我之前问过你。"):
        assert p.apply_correction_rules(text, store.get()["correction_rules"]) == text
    rules = [{"pattern": "绘画", "replacement": "会话", "enabled": True}]
    store.update_settings({"correction_rules": rules})
    saved = p.PrefsStore(store.path).get()
    assert p.apply_correction_rules("新开的绘画", saved["correction_rules"]) == "新开的会话"
    assert not p.DEFAULT_PREFS["correction_rules"]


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
    inv=[gpu.GPU("rocm","GPU-aaa","0000:01:00.0","AMD",12000,9000,"GPU-aaa",arch="gfx1100"),
         gpu.GPU("cuda","GPU-bbb","0000:02:00.0","NVIDIA",16000,8000,"GPU-bbb",0)]
    monkeypatch.setattr(d,"discover_devices",lambda:inv)
    monkeypatch.setattr(d,"eligible",lambda pref,cfg,devices:gpu.eligible(pref,cfg,devices,{}))
    monkeypatch.setattr(d,"available_ram_mib",lambda:100000)
    attempts = []

    def launch():
        attempts.append(a.device)
        a.process = Mock(pid=100)
        a.process.poll.return_value = None

    def info():
        return dict(pid=100,instance=a.instance,model=str(a.model_path),loaded=True,backend=a.device,
                    gpu_id=a._gpu.id if a._gpu else "",gpu_pci=a._gpu.pci if a._gpu else '',gpu_selector_bound=bool(a._gpu))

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
    a._write_clipboard = Mock()
    a.last_text = a.pending_text = ""
    a.session_active = False
    a._stop_lock = threading.RLock()
    a._asr_warming = False
    a._asr_unloading = False
    a._settings_open = False
    a._pending_stop_active = False
    a._preview_inflight = False
    a.delivered_count = 0
    a.error_count = 0
    a._failed_audio = []
    a._recent_sessions = d.deque(maxlen=3)
    a._recovered_text = ""
    a._recovery_inflight = False
    a._recovery_cancel = threading.Event()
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
    from test_dictation_clipboard import CopyServer
    from dictation_clipboard import ClipboardGuard
    a = app()
    clipboard = CopyServer()
    a._clipboard_guard = ClipboardGuard(clipboard)
    a.x11.paste.return_value = True
    jobs = []
    monkeypatch.setattr(d, "GLib", NS(timeout_add=lambda ms, f, *args: jobs.append((f, args))))
    for msg in ["first", "second"]:
        assert a._paste_text(msg, 11)
    for f, args in jobs:
        f(*args)
    assert [clipboard.text(s) for s in clipboard.selections] == ["original", "selected"]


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
    # CI VMs can have uptime below 65 seconds; keep the last activity positive.
    monkeypatch.setattr(d, "time", NS(monotonic=lambda: 1000.0))
    a.last_asr_activity = 935.0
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
    a.prefs.get.return_value = {**p.DEFAULT_PREFS, "persist_text_history": True}
    a._paste_text = Mock(return_value=True)
    a.segments = queue.Queue()
    for session in [a.session, a.session, d.Session(22)]:
        a.segments.put((b"\x01\x20" * 64, session))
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


def test_final_weak_tail():
    seg = d.SpeechSegmenter()
    for tag, count, voice in [(1, 30, True), (2, 20, False), (0, 10, False)]:
        for _ in range(count):
            assert seg.feed(bytes([tag]) * d.FRAME_BYTES, voice) is None
    pcm = seg.flush(final=True)
    assert len(pcm) == 60 * d.FRAME_BYTES
    assert pcm.count(b"\x02") == 20 * d.FRAME_BYTES


def test_short_tail_after_forced_split():
    seg = d.SpeechSegmenter(max_seconds=0.2)
    for _ in range(10):
        split = seg.feed(b"\x01" * d.FRAME_BYTES, True)
    assert split
    for _ in range(2):
        seg.feed(b"\x02" * d.FRAME_BYTES, True)
    assert seg.flush(final=True) == b"\x02" * (2 * d.FRAME_BYTES)
    seg.feed(b"\x02" * d.FRAME_BYTES, True)
    seg.feed(b"\x02" * d.FRAME_BYTES, True)
    assert not seg.flush(final=True)


def test_topic_hints():
    prefs = p.DEFAULT_PREFS
    assert "TypeScript" not in p.select_terms(prefs, "ChatGPT", title="聊天")[:6]
    assert "Testchip" in p.select_terms(prefs, "google-chrome", title="Testchip design")[:6]
    assert "TypeScript" in p.select_terms(prefs, "Code", title="TypeScript 项目")[:6]
    assert "显存" in p.select_terms(prefs, "ChatGPT", title="显卡配置")[:6]
    assert p.normalize_dictation("TypeScript 和 Testchip") == "TypeScript 和 Testchip"


def test_settings_preserve_unknown_fields(tmp_path):
    from dictation_settings import recording_settings
    store = p.PrefsStore(tmp_path / "prefs.json")
    store.update_settings({"llm_polish": {"api_key": "synthetic", "models": ["untouched"]},
                           "unknown": {"x": 1}})
    store.update_settings({"llm_polish": {"enabled": True}, "recording": {"drain_ms": 500}})
    data = store.get()
    assert data["unknown"] == {"x": 1}
    assert data["llm_polish"]["api_key"] == "synthetic"
    assert data["llm_polish"]["models"] == ["untouched"]
    assert data["llm_polish"]["enabled"]
    assert recording_settings(data, {"silence_ms": 1200, "drain_ms": 450,
                                     "asr_device": "auto", "asr_idle_seconds": 60})["drain_ms"] == 500


def test_manual_unload_gate(monkeypatch):
    a = app()
    a.asr = Mock()
    a.asr_ready = True
    a.asr_lock = threading.Lock()
    a.segments = queue.Queue()
    a.hotkey_label = "Ctrl+Alt"
    a.session_active = True
    assert not a._request_asr_unload()
    a.session_active = False
    a._preview_inflight = True
    assert not a._request_asr_unload()
    a._preview_inflight = False
    jobs = []
    monkeypatch.setattr(d.threading, "Thread", lambda target, args, **kwargs:
                        NS(start=lambda: jobs.append(lambda: target(*args))))
    monkeypatch.setattr(d, "GLib", NS(idle_add=lambda fn, *args: fn(*args)))
    assert a._request_asr_unload()
    assert a._asr_unloading
    assert not a._request_asr_unload()
    a.start_recording()
    assert not a.session_active
    jobs.pop()()
    a.asr.shutdown.assert_called_once()
    assert not a.asr_ready and not a._asr_unloading


def test_short_tail_after_silence_cut():
    seg = d.SpeechSegmenter(500)
    for _ in range(30):
        seg.feed(b"\x01" * d.FRAME_BYTES, True)
    for _ in range(25):
        split = seg.feed(bytes(d.FRAME_BYTES), False)
    assert split
    for _ in range(2):
        seg.feed(b"\x02" * d.FRAME_BYTES, True)
    assert seg.flush(final=True) == b"\x02" * (2 * d.FRAME_BYTES)


def test_short_tail_survives_drain():
    seg = d.SpeechSegmenter(1200)
    for _ in range(30):
        seg.feed(b"\x01" * d.FRAME_BYTES, True)
    for _ in range(60):
        split = seg.feed(bytes(d.FRAME_BYTES), False)
    assert split
    for _ in range(2):
        seg.feed(b"\x02" * d.FRAME_BYTES, True)
    for _ in range(23):
        assert not seg.feed(bytes(d.FRAME_BYTES), False)
    out = seg.flush(final=True)
    assert out.count(b"\x02") == 2 * d.FRAME_BYTES


def test_personal_hotword_order_and_removal():
    prefs = {"coding_mode": "auto", "hotwords": ["显存", "Testchip", "自定义词"]}
    assert p.select_terms(prefs, "ChatGPT", title="普通聊天")[:3] == prefs["hotwords"]
    prefs["hotwords"] = ["自定义词", "Testchip", "显存"]
    assert p.select_terms(prefs, "ChatGPT", title="普通聊天")[:3] == prefs["hotwords"]
    prefs["hotwords"] = ["自定义词"]
    generic = p.select_terms(prefs, "ChatGPT", title="普通聊天")
    assert "Testchip" not in generic and "显存" not in generic
    assert "Testchip" in p.select_terms(prefs, "ChatGPT", title="Testchip设计")
    assert "显存" in p.select_terms(prefs, "ChatGPT", title="GPU管理")


def _test_pcm(level, frames=10):
    import struct
    return struct.pack("<h", level) * (frames * 320)


def test_empty_asr_retries_same_pcm_and_no_context():
    pcm = _test_pcm(1000)
    asr = Mock()
    asr.transcribe.return_value = ""
    asr.retry_final.return_value = "原始尾音"
    result = d.recognize_final(asr, pcm, "hint", ["词典"], "", lambda: False)
    assert (result.text, result.outcome, result.attempts, result.first_outcome) == ("原始尾音", "ok", 2, "empty")
    asr.transcribe.assert_called_once_with(pcm, context_text="hint")
    asr.retry_final.assert_called_once_with(pcm)


def test_empty_low_level_tail_is_not_silence_and_recoverable():
    pcm = _test_pcm(80, 41)  # 0.82 s / RMS .00244; no claim of actual speech
    asr = Mock()
    asr.transcribe.return_value = ""
    result = d.recognize_final(asr, pcm, "hint", [], "", lambda: False)
    assert result.outcome == "empty_low_level_short" and result.attempts == 1
    assert result.stats["low_level_short"] and not result.stats["digital_silence"]
    asr.retry_final.assert_not_called()
    a = app()
    assert a._remember_failed_audio(a.session, pcm, result.outcome)
    assert a.error_count == 1 and a._prune_failed_audio()[0].pcm == pcm


def test_exact_zero_not_failure_or_inference():
    asr = Mock()
    result = d.recognize_final(asr, _test_pcm(0), "", [], "", lambda: False)
    assert result.outcome == "digital_silence" and not result.attempts
    assert not asr.mock_calls


@pytest.mark.parametrize("error,reason", [(RuntimeError("ASR_TRUNCATED"), "truncated"),
                                           (TimeoutError("private details"), "timeout")])
def test_unsafe_automatic_replay_blocked(error, reason):
    asr = Mock()
    asr.transcribe.side_effect = error
    result = d.recognize_final(asr, _test_pcm(1000), "", [], "", lambda: False)
    assert result.outcome == reason and result.attempts == 1
    asr.retry_final.assert_not_called()


def test_transient_error_one_retry_only_and_echo_guard():
    asr = Mock()
    asr.transcribe.side_effect = ConnectionResetError("do not log this")
    asr.retry_final.return_value = "个人词典热词"
    result = d.recognize_final(asr, _test_pcm(1000), "hint", [], "", lambda: False)
    assert result.outcome == "echo" and result.first_outcome == "transport" and result.attempts == 2
    assert result.text == ""
    asr.retry_final.assert_called_once()


def test_cancel_after_inference_no_retry():
    asr = Mock()
    stopped = threading.Event()
    def empty(*args, **kwargs):
        stopped.set()
        return ""
    asr.transcribe.side_effect = empty
    result = d.recognize_final(asr, _test_pcm(1000), "hint", [], "", stopped.is_set)
    assert result.outcome == "cancelled"
    asr.retry_final.assert_not_called()


def test_retry_final_only_owned_loaded_worker(monkeypatch):
    a = d.ASRClient(Path("/tmp/demo"), 18793)
    monkeypatch.setattr(a, "health", lambda: {"instance": "other"})
    decode = Mock(return_value="恢复")
    monkeypatch.setattr(a, "_decode", decode)
    expect = _test_pcm(1000)
    with pytest.raises(RuntimeError):
        a.retry_final(expect)
    decode.assert_not_called()
    monkeypatch.setattr(a, "_matches", lambda _: True)
    assert a.retry_final(expect) == "恢复"
    decode.assert_called_once_with(expect, "", timeout=15)


def test_failed_audio_bounded_expiry_and_cancel(monkeypatch):
    a = app()
    pcm = _test_pcm(1000)
    for i in range(d.FAILED_AUDIO_MAX_SEGMENTS + 2):
        assert a._remember_failed_audio(a.session, pcm, "empty")
    assert len(a._prune_failed_audio()) == d.FAILED_AUDIO_MAX_SEGMENTS
    old = a._failed_audio[0]
    old.timestamp -= d.FAILED_AUDIO_TTL + 1
    assert old not in a._prune_failed_audio()
    a.session.cancelled.set()
    assert not a._prune_failed_audio()
    assert not a._remember_failed_audio(a.session, pcm, "empty")


def test_manual_recovery_only_copyable_no_automatic_delivery_or_polisher(monkeypatch):
    a = app()
    a.asr = Mock()
    a.asr_lock = threading.Lock()
    a.prefs = Mock()
    a.prefs.get.return_value = p.DEFAULT_PREFS
    a.asr.retry_final.return_value = "恢复的尾音"
    a._paste_text = Mock()
    a.polisher = Mock()
    assert a._remember_failed_audio(a.session, _test_pcm(1000), "empty")
    entries = a._prune_failed_audio()
    a._recovery_inflight = True
    monkeypatch.setattr(d, "GLib", NS(idle_add=lambda f, *args: f(*args)))
    a._recover_failed_audio(entries)
    assert a._recovered_text == "恢复的尾音"
    assert not a._prune_failed_audio() and not a._recovery_inflight
    a._paste_text.assert_not_called()
    assert not a.polisher.mock_calls
    a._recover_failed_audio(entries)
    assert a._recovered_text == "恢复的尾音"  # same audio cannot be replayed twice


def test_log_metadata_no_transcript_or_context(capsys):
    a = app()
    asr = Mock()
    asr.transcribe.return_value = "private transcription"
    r = d.recognize_final(asr, _test_pcm(1000), "private context", [], "", lambda: False)
    a._log_asr_event(r.outcome, r.stats, attempts=r.attempts)
    log = capsys.readouterr().out
    assert "private" not in log and '"audio_ms"' in log and '"outcome": "ok"' in log


@pytest.mark.parametrize("invalid", ["", "    ", None, {"text": "bad"}])
def test_llm_invalid_text_preserves_local(invalid):
    a = app()
    a._polish_slots = threading.BoundedSemaphore(1)
    a.polisher = NS(polish=lambda *args, **kwargs: (invalid, "ok"))
    text, status, _ = a._polish_once(a.session, "本地识别", {"enabled": True}, [], "Code")
    assert text == "本地识别" and status == "guarded"


def test_capture_no_vad_is_recoverable_not_auto_transcribed():
    a = app()
    q = queue.Queue()
    rec = d.AudioRecorder(q)
    rec.process = Mock()
    rec.process.poll.return_value = None
    rec.start(a.session)
    chunk = _test_pcm(80, 1)
    for i in range(60):
        rec._handle_frame(chunk, False, .02)
    captured = rec.stop_session()
    assert q.empty()
    assert captured[0] == chunk * 60 and captured[1]["queued_segments"] == 0
    assert not rec._tape.pcm and rec.replay().pcm == chunk * 60
    a._collect_capture_report(a.session, captured)
    assert a.session.capture_outcome == "vad_no_segment"
    assert a.error_count == 1 and a._prune_failed_audio()[0].pcm == chunk * 60


def test_zero_sound_capture_no_false_failure():
    a = app()
    rec = d.AudioRecorder(queue.Queue())
    rec.process = Mock()
    rec.process.poll.return_value = None
    rec.start(a.session)
    for i in range(60):
        rec._handle_frame(bytes(d.FRAME_BYTES), False, 0)
    a._collect_capture_report(a.session, rec.stop_session())
    assert a.session.capture_outcome == "no_sound" and a.error_count == 0
    assert not a._prune_failed_audio()


def test_no_frames_distinct_and_no_recording_on_cancel():
    a = app()
    q = queue.Queue()
    rec = d.AudioRecorder(q)
    rec.process = Mock()
    rec.process.poll.return_value = None
    rec.start(a.session)
    a._collect_capture_report(a.session, rec.stop_session())
    assert a.session.capture_outcome == "no_mic_frames" and not a._prune_failed_audio()
    assert a.error_count == 1
    rec.start(a.session)
    for _ in range(30):
        rec._handle_frame(_test_pcm(80, 1), False, .03)
    cancelled_pcm, report = rec.stop_session(discard=True)
    assert not cancelled_pcm and report["discarded"] and not rec._tape.pcm and not rec.replay() and q.empty()


def test_capture_with_emitted_segments_does_not_duplicate_audio():
    rec = d.AudioRecorder(queue.Queue(), silence_ms=500)
    rec.process = Mock()
    rec.process.poll.return_value = None
    rec.start(d.Session(11))
    for i in range(25):
        rec._handle_frame(_test_pcm(1000, 1), True, .2)
    for i in range(25):
        rec._handle_frame(bytes(d.FRAME_BYTES), False, 0)
    assert rec.out_queue.qsize() == 1
    fallback, report = rec.stop_session()
    assert fallback == b"" and report["queued_segments"] == 1


def test_rapid_stop_start_flushes_old_audio_and_stale_drain_does_not_stop_new_session():
    a = app()
    a._asr_warming = True
    a._pending_stop_gen = 5
    a._pending_stop_active = True
    a.prefs = Mock()
    a.prefs.get.return_value = p.DEFAULT_PREFS
    a._prewarm_llm_in_background = Mock()
    a._play_sound = Mock()
    a.x11.focus.return_value = 99
    a.x11.title.return_value = "test"
    a.segments = queue.Queue()
    a.recorder = d.AudioRecorder(a.segments)
    a.recorder.process = Mock()
    a.recorder.process.poll.return_value = None
    old = a.session
    a._start_input_watch = Mock()
    a.recorder.start(old)
    for _ in range(25):
        a.recorder._handle_frame(_test_pcm(1000, 1), True, .3)
    a.start_recording()
    assert a.session is not old and a.recorder.target_window is a.session
    a._complete_stop_after_drain(5, 0)
    assert a.recorder._capturing
    pcm, finished_session = a.segments.get_nowait()
    assert pcm and finished_session is old
    a._paste_text = Mock(return_value=True)
    delivery = {}
    a._deliver_segment(old, "旧录音", delivery, threading.Event())
    assert delivery["state"] == "saved" and delivery["reason"] == "older_session"
    assert a.pending_text == "旧录音" and old.recognized == ["旧录音"]
    a._paste_text.assert_not_called()


def test_delivery_reason_and_full_copy_never_pastes(monkeypatch):
    a = app()
    a._paste_text = Mock(return_value=True)
    a.session.focus = 99
    a.x11.focus.return_value = 99
    result = {}
    a._deliver_segment(a.session, "第一段。", result, threading.Event())
    assert result["reason"] == "key_events_dispatched_unverified"
    a.x11.focus.return_value = 98
    result = {}
    a._deliver_segment(a.session, "第二段。", result, threading.Event())
    assert result["state"] == "saved" and result["reason"] == "focus_changed"
    assert a.session.recognized == ["第一段。", "第二段。"]
    assert a.pending_text == "第二段。"
    assert a._paste_text.call_count == 1
    clip = Mock()
    monkeypatch.setattr(d, "Gdk", NS(SELECTION_CLIPBOARD="c"))
    monkeypatch.setattr(d, "Gtk", NS(Clipboard={"c": clip}))
    a._restore_clipboards = Mock()
    a._write_clipboard.assert_called_once_with("第二段。")
    del a._write_clipboard
    a._copy_session_text(a.session)
    clip.set_text.assert_called_once_with("第一段。第二段。", -1)
    assert a._paste_text.call_count == 1 and a.pending_text == "第二段。"
    a._return_to_ready()
    assert "待取回文字" in a.bubble.set_state.call_args.args[1]


@pytest.mark.parametrize("changed", ["same", "device", "model", "policy", "exited"])
def test_standby_only_activates_for_revalidated_configuration(monkeypatch, changed):
    client = d.ASRClient(Path("/tmp/synthetic"), 17987)
    amd = gpu.GPU("rocm", "GPU-aaa", "0000:01:00.0", "AMD", 12000, 9000, "GPU-aaa", arch="gfx1100")
    cuda = gpu.GPU("cuda", "GPU-bbb", "0000:02:00.0", "NV", 12000, 9000, "GPU-bbb")
    monkeypatch.delenv("DICTATION_ASR_STANDBY", raising=False)
    monkeypatch.setattr(d, "available_ram_mib", lambda: 16000)
    monkeypatch.setattr(d, "discover_devices", lambda: [cuda, amd])
    monkeypatch.setattr(d, "eligible", lambda pref, cfg, devices: gpu.eligible(pref, cfg, devices, {}))
    standby = Mock()
    standby.poll.return_value = None
    client._spawn_worker = Mock(side_effect=[standby, Mock()])
    client.prepare_standby()
    client._spawn_worker.assert_called_once_with(amd, standby=True)
    assert client.process is None and not standby.stdin.write.called
    client._gpu = amd
    if changed == "device":
        client._gpu = cuda
    elif changed == "model":
        client.model_path = Path("/tmp/other")
    elif changed == "policy":
        client.device_policy["cpu_threads"] += 1
    elif changed == "exited":
        standby.poll.return_value = 1
    client._start_worker()
    assert client._standby is None
    if changed == "same":
        standby.stdin.write.assert_called_once_with(b"1")
        assert client.process is standby
    else:
        assert client.process is not standby and not standby.stdin.write.called
        standby.wait.assert_called_once()
    client.close()


def test_standby_respects_low_memory_and_opt_out(monkeypatch):
    client = d.ASRClient(Path("/tmp/synthetic"), 17987)
    client._spawn_worker = Mock()
    monkeypatch.setattr(d, "available_ram_mib", lambda: 256)
    client.prepare_standby()
    monkeypatch.setattr(d, "available_ram_mib", lambda: 16000)
    monkeypatch.setenv("DICTATION_ASR_STANDBY", "0")
    client.prepare_standby()
    client._spawn_worker.assert_not_called()
