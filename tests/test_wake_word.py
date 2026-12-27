from __future__ import annotations

import queue
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "loud_dictation"))

import dictation as d
from wake_word import (
    WakeWordEngine,
    build_keywords_text,
    load_valid_tokens,
    normalize_wake_settings,
    phrase_to_tokens,
    resolve_kws_model,
    strip_trailing_stop_phrase,
)


def test_normalize_wake_settings_defaults_and_bounds():
    assert not normalize_wake_settings({})["auto_enter"]
    assert not normalize_wake_settings({"auto_enter": "false"})["auto_enter"]
    assert normalize_wake_settings({"auto_enter": True})["auto_enter"]
    cfg = normalize_wake_settings({"phrases": "小鱼在吗，你好小鱼\n小鱼在吗\n啊", "threshold": 9, "silence_stop_ms": 200})
    assert cfg["phrases"] == ["小鱼在吗", "你好小鱼"]
    assert cfg["threshold"] == 0.85
    assert cfg["silence_stop_ms"] == 2000
    assert cfg["enabled"] is False
    assert cfg["stop_threshold"] == cfg["threshold"]
    assert normalize_wake_settings({})["stop_threshold"] == 0.20
    assert normalize_wake_settings({"stop_phrases": ["完毕"]})["stop_threshold"] == 0.25
    assert normalize_wake_settings({"threshold": .3, "stop_threshold": .4})["stop_threshold"] == .4


def test_phrase_to_tokens_with_real_model_if_present():
    pytest.importorskip("pypinyin")
    model = resolve_kws_model()
    if model is None:
        pytest.skip("local KWS model not installed")
    valid = load_valid_tokens(model.tokens)
    toks = phrase_to_tokens("小鱼在吗", valid)
    assert toks == ["x", "iǎo", "y", "ú", "z", "ài", "m", "a"]
    kw = build_keywords_text(["小鱼在吗"], valid, stop_phrases=["好了小鱼"], score=1.5, threshold=0.25)
    assert "@wake:小鱼在吗" in kw and "@stop:好了小鱼" in kw
    with pytest.raises(ValueError):
        phrase_to_tokens("hey fish", valid)


def test_wake_engine_pause_drains_and_marks_reset():
    engine = WakeWordEngine(on_trigger=lambda _p: None)
    engine._settings = normalize_wake_settings({"enabled": True, "phrases": ["小鱼在吗"]})
    engine.status = "listening"
    engine.feed_pcm(b"\x01\x00" * 320)
    assert not engine._queue.empty()
    for mode in ("stop", "paused", "wake"):
        epoch = engine._mode_gen
        engine.set_mode(mode)
        assert engine.mode == mode and engine._mode_gen > epoch and engine._queue.empty()
        engine.feed_pcm(b"idle")
        engine.feed_pcm(b"active", active=True)
        if mode == "paused":
            assert engine._queue.empty()
        else:
            assert engine._queue.qsize() == 1
            epoch, _, pcm = engine._queue.queue[0]
            assert epoch == engine._mode_gen
            assert pcm == (b"idle" if mode == "wake" else b"active")


def test_recorder_skip_preroll_and_idle_callback():
    q: queue.Queue = queue.Queue()
    rec = d.AudioRecorder(q, silence_ms=1200)
    seen = []
    active = []
    rec.on_active_frame = active.append
    rec.on_idle_frame = seen.append
    rec._handle_frame(b"\x00" * 640, False, 0.01)
    assert len(seen) == 1
    rec._ring.append((1, b"\x05" * 640, True))
    rec._capturing = False
    rec.ensure_running = Mock()
    rec.process = Mock()
    rec.process.poll.return_value = None
    rec.start(target_window=None, seed_preroll=False)
    assert len(rec.segmenter.pre_roll) == 0
    rec._handle_frame(b"\x03" * 640, True, 0.2)
    assert len(seen) == 1  # idle callback must not fire while capturing
    assert active == [b"\x03" * 640]
    assert rec.last_voice_at > 0.0
    assert rec._capture_voice_frames == 1


def test_wake_autotimeout_stops_after_speech_and_cancels_when_silent():
    app = d.DictationApplication.__new__(d.DictationApplication)
    app.closed = False
    app.session_active = True
    app._wake_session = True
    app._wake_silence_stop_ms = normalize_wake_settings({})["silence_stop_ms"]
    app._wake_no_speech_ms = normalize_wake_settings({})["no_speech_timeout_ms"]
    app.session = d.Session(None)
    app.recorder = d.AudioRecorder(queue.Queue(), 1200)
    app.stop_recording = Mock()
    app.cancel_recording = Mock()

    # Silent past no-speech timeout -> cancel
    app.recorder.capture_started_at = time.monotonic() - 29.0
    assert app._check_wake_autotimeout(app.session) is True
    app.recorder.capture_started_at -= 2
    app.recorder._capture_voice_frames = 0
    app.recorder.voice_started = False
    assert app._check_wake_autotimeout(app.session) is False
    app.cancel_recording.assert_called_once()

    # Spoke then paused past silence_stop_ms -> stop
    app.recorder._capture_voice_frames = 10
    app.recorder.last_voice_at = time.monotonic() - 29.0
    assert app._check_wake_autotimeout(app.session) is True
    app.recorder.last_voice_at -= 2
    assert app._check_wake_autotimeout(app.session) is False
    app.stop_recording.assert_called_once()


def test_stop_defaults_and_overlap():
    cfg = normalize_wake_settings({})
    assert cfg["stop_phrases"] == ["好了小鱼"]
    assert cfg["silence_stop_ms"] == cfg["no_speech_timeout_ms"] == 30000
    assert normalize_wake_settings({"stop_phrases": []})["stop_phrases"] == []
    with pytest.raises(ValueError, match="不能相同"):
        normalize_wake_settings({"stop_phrases": ["小鱼，在吗？"]}, reject_overlap=True)


@pytest.mark.parametrize("text,expected", [
    ("正文好了小鱼", "正文"), ("正文，好了，小鱼。", "正文"),
    ("正文，好了，小雨。", "正文"), ("好了，小雨。", ""),
    ("好了小鱼", ""), ("好了小鱼继续说。", "好了小鱼继续说。"),
    ("今天下小雨。", "今天下小雨。"),
    ("文件写完了吗？好了，小鱼。", "文件写完了吗？"),
    ("正文。好了，小雨。好的，小鱼！好了小鱼。", "正文。"),
    ("这是养好的小鱼。", "这是养好的小鱼。"),
    ("刚才说的是“好了小鱼”。", "刚才说的是“好了小鱼”。"),
    ("正文，好了小宇。", "正文，好了小宇。"),
    ("可以吗？好了，小玉。", "可以吗？"),
    ("请看。好了，小云。", "请看。"),
    ("好了小玉！", ""),
    ("正文。好了，小雨。好了，小云！", "正文。"),
    ("今天见到了小玉。", "今天见到了小玉。"),
    ("已经约好了小玉。", "已经约好了小玉。"),
    ("我联系好了小云。", "我联系好了小云。"),
    ("我说的是“好了，小玉”。", "我说的是“好了，小玉”。"),
    ("好的小玉那。", "好的小玉那。"),
    ("好了，小玉。接着说。好了，小鱼。", "好了，小玉。接着说。"),
    ("正文，好了 小 鱼！", "正文"),
    ("……", "……"),
])
def test_stop_suffix(text, expected):
    pytest.importorskip("pypinyin")
    assert strip_trailing_stop_phrase(text, ["好了小鱼"]) == expected
    assert strip_trailing_stop_phrase(text, []) == text


@pytest.mark.parametrize("mode,words,triggered,expected", [
    ("current", ["正文，好了，小雨。"], True, ["正文"]),
    ("current", ["好了小鱼"], True, []),
    ("current", ["保留前文。好了，", "小雨。"], True, ["保留前文。"]),
    ("current", ["好了，", "小鱼。"], True, []),
    ("current", ["说的是小玉。好了，", "小玉。"], True, ["说的是小玉。"]),
    ("current", ["正文。好了，小玉。"], False, ["正文。好了，小玉。"]),
    ("pair", ["正文？好了，", "小云。"], True, ["正文？"]),
    ("current", ["已经准备好了。", "继续说。"], False, ["已经准备好了。", "继续说。"]),
    ("current", ["正文好了小鱼"], False, ["正文好了小鱼"]),
    ("pair", ["正文，", "好了，小雨。"], True, ["正文"]),
    ("pair", ["好了，", "小鱼。"], True, []),
    ("pair", ["正文好了小鱼", "接着说。", "好了小鱼"], True, ["正文好了小鱼", "接着说。"]),
])
def test_stop_delivery(monkeypatch, mode, words, triggered, expected):
    pytest.importorskip("pypinyin")
    from test_dictation_pair_integration import harness, put
    app = harness(monkeypatch, words)
    app.session.segment_mode = mode
    app.session.wake_stop_triggered = triggered
    app.session.wake_stop_phrases = ("好了小鱼",)
    app.prefs.get.return_value["llm_polish"].update(enabled=False, segment_mode=mode)
    put(app, app.session, len(words))
    app._queue_session_finish(app.session)
    app._transcribe_loop()
    assert [c.args[0] for c in app._paste_text.call_args_list] == expected
    assert app.session.recognized == expected
    assert app.session.training_pending == 0


def test_manual_recording_ignores_stop_and_wake_recording_stops_immediately():
    app = d.DictationApplication.__new__(d.DictationApplication)
    app.closed = False
    app.session_active = True
    app.session = d.Session(None)
    app._wake_session = False
    app.stop_recording = Mock()
    app._sync_wake_pause()
    app._on_wake_stop_triggered("好了小鱼")
    app.stop_recording.assert_not_called()
    assert not app.session.wake_stop_triggered
    app._wake_session = True
    app._on_wake_stop_triggered("好了小鱼")
    app.stop_recording.assert_called_once_with(drain_ms=0)
    assert app.session.wake_stop_triggered


def test_companion_values_seconds_and_overlap():
    from dictation_companion_ui import CompanionPage
    page = Mock()
    page.phrases_view.get_buffer.return_value.get_text.return_value = "小鱼在吗"
    stop = page.stop_phrases_view.get_buffer.return_value
    stop.get_text.return_value = ""
    page.wake_enabled.get_active.return_value = False
    page.silence_spin.get_value_as_int.return_value = 30
    page.timeout_spin.get_value_as_int.return_value = 120
    page.appearance.values.return_value = {"size": 272}
    comp, wake = CompanionPage.values(page)
    assert comp["size"] == 272 and wake["stop_phrases"] == []
    assert (wake["silence_stop_ms"], wake["no_speech_timeout_ms"]) == (30000, 120000)
    stop.get_text.return_value = "小鱼，在吗？"
    with pytest.raises(ValueError, match="不能相同"):
        CompanionPage.values(page)


def test_companion_page_roundtrip_on_gtk():
    if not d.Gtk.init_check()[0]:
        pytest.skip("requires GTK display")
    from dictation_companion_ui import CompanionPage
    saved = {"companion": {"size": 336}, "wake_word": {"silence_stop_ms": 2000,
                                                        "no_speech_timeout_ms": 120000}}
    page = CompanionPage(saved)
    try:
        assert not page.auto_enter.get_active()
        page.auto_enter.set_active(True)
        assert page.threshold_spin.get_value() == .25
        assert page.stop_threshold_spin.get_value() == .20
        page.stop_threshold_spin.set_value(.35)
        assert page.silence_spin.get_value_as_int() == 2
        assert page.timeout_spin.get_value_as_int() == 120
        comp, wake = page.values()
        assert wake["auto_enter"]
        assert comp["size"] == 336
        assert wake["threshold"] == .25 and wake["stop_threshold"] == .35
        assert wake["silence_stop_ms"] == 2000 and wake["no_speech_timeout_ms"] == 120000
        page.stop_phrases_view.get_buffer().set_text("小鱼在吗")
        with pytest.raises(ValueError, match="不能相同"):
            page.values()
    finally:
        page.destroy()


def test_stale_stop_callback_and_only_matched_phrase():
    app = d.DictationApplication.__new__(d.DictationApplication)
    app.closed = False
    app.session_active = app._wake_session = True
    app._wake_stop_phrases = ("好了小鱼", "完毕")
    app.session = d.Session(None)
    app.stop_recording = Mock()
    app._on_wake_stop_triggered("好了小鱼", d.Session(None))
    app.stop_recording.assert_not_called()
    app._on_wake_stop_triggered("好了小鱼", app.session)
    assert app.session.wake_stop_phrases == ("好了小鱼",)
    assert strip_trailing_stop_phrase("执行完毕。", app.session.wake_stop_phrases) == "执行完毕。"
    assert strip_trailing_stop_phrase("他喜欢玩笔。", ["完毕"]) == "他喜欢玩笔。"


def test_configured_ten_seconds_and_manual_timeout(monkeypatch):
    app = d.DictationApplication.__new__(d.DictationApplication)
    app.closed = False
    app.session_active = app._wake_session = True
    app.session = d.Session(None)
    app.recorder = d.AudioRecorder(queue.Queue(), 1200)
    app.stop_recording = Mock()
    app.cancel_recording = Mock()
    cfg = normalize_wake_settings({"silence_stop_ms": 10000, "no_speech_timeout_ms": 10000})
    app._wake_silence_stop_ms = cfg["silence_stop_ms"]
    app._wake_no_speech_ms = cfg["no_speech_timeout_ms"]
    monkeypatch.setattr(d.time, "monotonic", lambda: 100.)
    app.recorder.capture_started_at = 90.
    app._wake_session = False
    assert not app._check_wake_autotimeout(app.session)
    app.cancel_recording.assert_not_called()
    app._wake_session = True
    assert not app._check_wake_autotimeout(app.session)
    app.cancel_recording.assert_called_once()
    app.recorder._capture_voice_frames = 3
    app.recorder.last_voice_at = 90.1
    assert app._check_wake_autotimeout(app.session)
    app.stop_recording.assert_not_called()
    app.recorder.last_voice_at = 90.
    assert not app._check_wake_autotimeout(app.session)
    app.stop_recording.assert_called_once()


@pytest.mark.parametrize("ending", ["好了，小雨。好了，小鱼。", "好了，小玉。", "好了，小云。"])
def test_batch_polisher_receives_body_only(monkeypatch, ending):
    from test_dictation_batch import batch_app, Piece
    app = batch_app(monkeypatch, [])
    session = app.session
    session.wake_stop_triggered = True
    session.wake_stop_phrases = ("好了小鱼",)
    session.segment_counter = 1
    raw = "这是正文。" + ending
    session.batch.add(Piece(1, raw, raw))
    job, = session.batch.seal()
    result = app._polish_character_batch(session, job, session.batch_cfg)
    assert result.text == "这是正文。"
    assert app.polisher.polish_batch.call_args.args[0] == "这是正文。"
    assert job.raw == raw


def test_missing_last_segment_does_not_trim_earlier_content():
    from dictation_batch import BatchSession, Piece, Result
    session = d.Session(None, wake_stop_triggered=True, wake_stop_phrases=("好了小鱼",))
    session.segment_counter = 2
    session.missing_segments.add(2)
    batch = BatchSession()
    body = "请记录好了小鱼。"
    batch.add(Piece(1, body, body))
    job, = batch.seal()
    results = [Result(job, body, "off")]
    assert session.batch_draft(results) == body
    session.recovered_segments[2] = "继续， 好了，小鱼。"
    assert session.batch_draft(results, repair=True) == body + "继续"


def test_decoder_modes_keep_silence_and_reset_context(monkeypatch, tmp_path):
    import threading
    from types import SimpleNamespace
    import wake_word as w

    ready = threading.Event()
    received = threading.Event()
    streams = []
    configs = []

    class Spotter:
        def __init__(self, **kw):
            configs.append((kw["max_active_paths"], kw["num_trailing_blanks"],
                            Path(kw["keywords_file"]).read_text()))

        def create_stream(self):
            frames = []
            streams.append(frames)

            def accept(rate, chunk):
                assert rate == 16000
                frames.append(len(chunk))
                received.set()
            return SimpleNamespace(accept_waveform=accept)

        def is_ready(self, stream):
            return False

    monkeypatch.setitem(sys.modules, "sherpa_onnx", SimpleNamespace(KeywordSpotter=Spotter))
    model = w.KWSModelFiles(tmp_path, *(tmp_path / name for name in ("tokens", "enc", "dec", "join")))
    model.tokens.write_text("a 1\n")
    monkeypatch.setattr(w, "resolve_kws_model", lambda _: model)
    monkeypatch.setattr(w, "phrase_to_tokens", lambda *_: ["a"])
    engine = WakeWordEngine(Mock(), on_status=lambda status, _: ready.set() if status == "listening" else None)
    engine.configure({"enabled": True})
    try:
        assert ready.wait(2)
        assert configs == [(8, 1, "a :1.50 #0.25 @wake:小鱼在吗\n"),
                           (16, 1, "a :1.50 #0.20 @stop:好了小鱼\n")]
        for mode in ("wake", "stop", "stop", "paused", "stop"):
            engine.set_mode(mode)
            received.clear()
            engine.feed_pcm(bytes(640), active=mode != "wake")
            if mode != "paused":
                assert received.wait(2)
        assert streams == [[320], [320, 320], [320]]
    finally:
        engine.close()


@pytest.mark.parametrize("state", ["attempted", "saved", "polishing", "single"])
def test_wake_returns_after_delivery_before_notification_expires(monkeypatch, state):
    from testsupport import app
    a = app()
    a.wake = WakeWordEngine(Mock())
    a.wake._settings = normalize_wake_settings({"enabled": True})
    a.wake.status = "paused"
    a.wake.set_mode("paused")
    if state != "single":
        a.session.batch = d.BatchSession()
        a.session.batch_delivery_state = state
        if state == "polishing":
            a.session.batch_delivery_state = "attempted"
            a.session.batch_delivery = "paste"
            a.session.pending_late_tickets.add(1)
    monkeypatch.setattr(d.GLib, "timeout_add", Mock())
    a._on_session_finished(a.session)
    assert a.wake.armed
    a.banner.hide_banner.assert_not_called()
    a.session_active = True
    a._wake_session = False
    a._sync_wake_pause()
    a._on_session_finished(a.session)
    assert a.wake.mode == "paused"


@pytest.mark.parametrize("enabled, running, fails", [
    (False, False, False), (True, True, False), (True, False, True), (True, False, False),
])
def test_idle_wake_recovers_disconnected_mic_only_when_enabled(enabled, running, fails):
    from testsupport import app
    a = app()
    a.recorder = Mock(running=running)
    a.recorder.ensure_running.side_effect = OSError("device unavailable") if fails else None
    a.wake = Mock(enabled=enabled)
    a._sync_wake_settings = Mock()
    a._apply_recording_settings = Mock()
    a._asr_busy = Mock(return_value=False)
    a.asr_idle_seconds = 0
    assert a._check_asr_idle()
    if enabled and not running:
        a.recorder.ensure_running.assert_called_once()
        a.wake.set_mode.assert_called_with("paused" if fails else "wake")
    else:
        a.recorder.ensure_running.assert_not_called()
