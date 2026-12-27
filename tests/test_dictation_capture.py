"""Synthetic PCM only. No real mic, network, user recordings or paste."""
import queue
import subprocess
import tempfile
import threading
from unittest.mock import Mock
import numpy as np
import pytest
import dictation as d
import dictation_capture as cap
from test_dictation_batch import batch_app, put, workers, spin_until, close

Z = bytes(cap.FRAME_BYTES)
LOUD = b"\x17\x03"*320


def recorder():
    rec = d.AudioRecorder(queue.Queue())
    rec.process = Mock()
    rec.process.poll.return_value = None
    s = d.Session(11)
    rec.start(s)
    return rec, s


def feed(rec, pcm, voice=False):
    for i in range(0, len(pcm), len(Z)):
        rec._handle_frame(pcm[i:i+len(Z)], voice, .01)


def quiet_no():
    pytest.importorskip("webrtcvad")
    try:
        pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
            "-i", "flite=text='no':voice=slt", "-ar", "16000", "-ac", "1", "-f", "s16le", "pipe:1"])
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("synthetic test requires ffmpeg with flite")
    x = np.frombuffer(pcm, "<i2").astype(float)
    pcm = (x*.002*32768/np.sqrt(np.mean(x*x))).astype("<i2").tobytes()
    return pcm + bytes(-len(pcm)%len(Z))


def test_quiet_negative_between_and_after_normal_segments():
    rec, s = recorder()
    weak = quiet_no()
    feed(rec, LOUD*45, True)
    feed(rec, Z*100 + weak + Z*110)
    feed(rec, LOUD*45, True)
    feed(rec, Z*100 + weak)
    _, report = rec.stop_session()
    tape = rec.replay()
    end = 0
    assert report["rescued_segments"] == 2
    assert report["queued_segments"] == 4
    for index in range(1, 5):
        pcm, session = rec.out_queue.get_nowait()
        span = s.audio_spans[id(pcm)]
        assert s is session and s.training_order[id(pcm)] == index
        assert span.rescued == (index in (2, 4))
        assert end <= span.start < span.end
        assert pcm == tape.pcm[span.start*640:span.end*640]
        end = span.end
    assert report["submitted_ms"] <= report["captured_ms"]


def test_retains_post_key_only_and_does_not_trim_stop_tail():
    rec, s = recorder()
    rec.stop_session(discard=True)
    feed(rec, LOUD*20, True)
    rec.start(s)
    feed(rec, LOUD*8, True)
    feed(rec, Z*22)
    rec.stop_session()
    pcm, _ = rec.out_queue.get_nowait()
    assert pcm == LOUD*28 + Z*22
    assert s.training_trim[id(pcm)] == 20*640
    assert s.audio_spans[id(pcm)] == cap.Span(0, 30)
    assert rec.replay().pcm == LOUD*8 + Z*22
    s.cancelled.set()
    assert rec.replay() is None


def test_long_uncut_session_can_replay_in_order_and_expires(monkeypatch):
    rec, s = recorder()
    pcm = LOUD*4 + Z*1575 + LOUD*3
    feed(rec, pcm)
    fallback, report = rec.stop_session()
    assert report["queued_segments"] == 0 and fallback == pcm
    assert rec.replay().pcm == pcm
    parts = list(cap.split_pcm(fallback))
    assert len(parts) == 2 and b"".join(parts) == pcm and max(map(len,parts)) <= 25000*32
    expires = rec._replay[0]
    monkeypatch.setattr(d.time, "monotonic", lambda: expires)
    assert rec.replay() is None and rec._replay is None
    rec.start(d.Session(12))
    feed(rec, LOUD*20, True)
    rec.stop_session(discard=True)
    assert rec.replay() is None and rec.out_queue.empty()


def test_gap_scan_failure_does_not_break_primary(monkeypatch):
    monkeypatch.setattr(cap, "weak_spans", Mock(side_effect=ValueError()))
    rec, s = recorder()
    feed(rec, Z*1400)
    feed(rec, LOUD*45, True)
    rec.stop_session()
    assert rec.out_queue.qsize() == 1 and rec.replay().end == 1445


def test_steady_noise_impulse_silence_are_not_utterances():
    rng = np.random.default_rng(8)
    assert not cap.weak_spans(Z*25 + LOUD + Z*25)
    for rms in (10, 25, 55, 100, 250, 500):
        pcm = rng.normal(0, rms, 320*150).astype("<i2").tobytes()
        assert not cap.weak_spans(pcm)


def test_unexpected_eof_reconnects_while_recording_only():
    rec, s = recorder()
    rec.ensure_running = Mock()
    with tempfile.TemporaryFile() as f:
        rec.process.stdout = f
        rec._read(rec.process, threading.Event())
    assert s.mic_interrupted and rec._reconnects == 1
    rec.ensure_running.assert_called_once()
    rec.stop_session()


def test_truncation_splits_losslessly_and_timeout_is_not_replayed():
    a = Mock()
    a.transcribe.side_effect = RuntimeError("ASR_TRUNCATED")
    a.retry_final.side_effect = ["保留。", "禁止删除。"]
    pcm = LOUD*100 + Z*8 + LOUD*100
    r = d.recognize_final(a, pcm, "", [], "", lambda: False, repair=True)
    assert r.text == "保留。禁止删除。" and r.attempts == 3
    assert b"".join(c.args[0] for c in a.retry_final.call_args_list) == pcm
    a.transcribe.side_effect = TimeoutError()
    r = d.recognize_final(a, pcm, "", [], "", lambda: False, repair=True)
    assert r.outcome == "timeout" and a.retry_final.call_count == 2


@pytest.mark.parametrize("repaired", [True, False])
def test_auto_retry_missing_middle_and_explicit_repair_never_pastes_twice(monkeypatch, repaired):
    a = batch_app(monkeypatch, ["先检查。", RuntimeError(), "再继续。"], delivery="paste")
    a.asr.retry_final.side_effect = ["不要提交。"] if repaired else [RuntimeError(), "不要提交。"]
    ts = workers(a)
    try:
        put(a, a.session, 3)
        a._queue_session_finish(a.session)
        spin_until(lambda: a._on_session_finished.called)
        middle = "不要提交。" if repaired else ""
        assert a._fixture_paste.call_args.args[0] == "先检查。"+middle+"再继续。"
        if not repaired:
            assert 2 in a.session.missing_segments
        assert a.session.training_pending == 0
        if not repaired:
            a._recover_failed_audio(a._prune_failed_audio())
            assert a._recovered_text == "先检查。不要提交。再继续。"
        assert not a._prune_failed_audio() and a._fixture_paste.call_count == 1
    finally:
        close(a, ts)


def test_stop_pastes_immediately_and_schedules_one_late_replacement(monkeypatch):
    a = batch_app(monkeypatch, ["先检查版图"], delivery="paste")
    a.session.batch_cfg["wait_ms"] = 5000
    d.GLib.timeout_add = Mock()
    unblock = threading.Event()
    def late(*args, **kw):
        unblock.wait(4)
        return "先检查版图。", "ok"
    a.polisher.polish_batch.side_effect = late
    ts = workers(a)
    try:
        put(a, a.session, 1)
        a._queue_session_finish(a.session)
        spin_until(lambda: a._on_session_finished.called, .8)
        assert a._fixture_paste.call_args.args[0] == "先检查版图"
        unblock.set()
        spin_until(lambda: not a._batch_queue.unfinished_tasks)
        assert a.session.late_edits == {0: "先检查版图。"}
        assert not a.session.pending_late_tickets
        assert d.GLib.timeout_add.call_args.args[1:] == (a._apply_late_batch_edit, a.session, True)
        assert a._fixture_paste.call_count == 1
    finally:
        unblock.set()
        close(a, ts)


def test_replay_all_errors_keeps_original_no_corpus_no_paste(monkeypatch):
    a = batch_app(monkeypatch, [], delivery="paste")
    tape = cap.CaptureTape()
    tape.append(LOUD*1400)
    a._recovered_text = "原稿"
    a.asr.retry_final.side_effect = [RuntimeError(), "", "第一句。", "第二句。"]
    a._decode_recording(tape)
    assert a._recovered_text == "原稿"
    a._decode_recording(tape)
    assert a._recovered_text == "第一句。第二句。"
    assert not a.corpus.offer.called and not a._fixture_paste.called
    assert not a.polisher.polish_batch.called


def test_all_missing_never_pastes_markers_and_recovers_in_order(monkeypatch):
    a = batch_app(monkeypatch, [RuntimeError(), RuntimeError()], delivery="paste")
    a.asr.retry_final.side_effect = [RuntimeError(), RuntimeError(), "第一句。", "第二句。"]
    ts = workers(a)
    try:
        put(a, a.session, 2)
        a._queue_session_finish(a.session)
        spin_until(lambda: a._on_session_finished.called)
        assert not a._fixture_paste.called
        a._recover_failed_audio(a._prune_failed_audio())
        assert a._recovered_text == "第一句。第二句。"
        assert not a._fixture_paste.called
    finally:
        close(a, ts)


def test_background_cooldown_after_two_timeouts(monkeypatch):
    a = batch_app(monkeypatch, [], delivery="paste")
    a._polish_character_batch = Mock(side_effect=lambda s,j,c: d.BatchResult(j,j.local,"timeout"))
    ts = workers(a)
    try:
        for i in range(3):
            job = a.session.batch.add(d.BatchPiece(i+1, "字"*180+"。", "字"*180+"。"))[0]
            a._enqueue_batch_job(a.session, job)
        spin_until(lambda: not a._batch_queue.unfinished_tasks)
        assert a._polish_character_batch.call_count == 2
        assert a.session.batch.results[2].status == "cooldown"
    finally:
        close(a, ts)


def test_failed_delivery_remains_visible_after_banner(monkeypatch):
    a = batch_app(monkeypatch, [], delivery="paste")
    a.session.unsent_parts.append("暂存的整篇")
    a.bubble.state = "idle"
    a._return_to_ready()
    assert a.bubble.set_state.call_args.args[0] == "saved"
    a.session.copied_draft = True
    a._return_to_ready()
    assert a.bubble.set_state.call_args.args[0] == "idle"
