"""Synthetic PCM only: no live microphone, real histories, running models or GPU."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
from unittest.mock import Mock
import pytest
import dictation_training_data as d

NOW = 1798257000


def wave(salt=0):
    return b"".join(
        struct.pack("<h", int(1500 * math.sin(i * 0.0625 + salt * 0.12)))
        for i in range(3200)
    )


def ds(tmp, **kw):
    return d.Dataset(tmp / "corpus", mount=None, reserve=0, clock=lambda: NOW, **kw)


def info(i=0, **kw):
    return {
        "session_id": f"{i:032x}",
        "session_started_at": NOW + i * 1800,
        "preroll_trimmed_ms": 0,
        "raw": "误识别词",
        "after_rules": "纠错猜测",
        "candidate": "模型猜测",
        "delivered": "模型猜测",
        "delivery": "sent",
        "polish_status": "ok",
    } | kw


def session(i=0):
    import dictation as a

    return a.Session(None, training_id=f"{i:032x}", training_started_at=NOW + i * 1800)


def save(c, s, pcm, trim=0, delivery="sent"):
    c.begin(s)
    c.offer(s, pcm, trim, "raw", "local", "candidate", delivery, "ok")


def test_default_off_cancel_and_pause_never_persist_pcm(tmp_path):
    db = ds(tmp_path)
    c = d.Collector(db)
    try:
        s = session()
        save(c, s, wave())
        c.finish(s)
        assert not db.root.exists()
        c.enable(True)
        s = session(1)
        save(c, s, wave(1))
        s.cancelled.set()
        c.cancel(s)
        c.finish(s)
        assert not db.list() and c.tasks.empty()
        s = session(2)
        save(c, s, wave(2))
        assert not db.list()
        c.enable(False)
        c.finish(s)
        assert not db.list() and not db.enabled()
    finally:
        c.close()


def test_real_flac_roundtrip_and_all_metadata(tmp_path):
    db = ds(tmp_path)
    db.set_enabled(True)
    pcm = wave(4)
    ident = db.add(info(1, preroll_trimmed_ms=240), pcm)
    r = db.list()[0]
    path = db.audio_path(ident)
    assert r["pcm_sha256"] == hashlib.sha256(pcm).hexdigest()
    decode = subprocess.run(
        [
            "/usr/bin/ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    assert decode == pcm and r["duration_ms"] == 200 and r["preroll_trimmed_ms"] == 240
    import soundfile as sf

    assert sf.info(path).frames == len(pcm) // 2
    decoded, rate = sf.read(path, dtype="int16")
    assert rate == 16000 and decoded.astype("<i2").tobytes() == pcm
    assert r["review_status"] == "pending" and r["gold"] == ""
    assert [
        r[k]
        for k in [
            "raw",
            "after_rules",
            "candidate",
            "delivered",
            "delivery",
            "polish_status",
        ]
    ] == ["误识别词", "", "", "", "sent", "not_collected"]
    with db.connect() as conn:
        assert (
            conn.execute(
                "SELECT raw_only FROM capture_meta WHERE sample_id=?", (ident,)
            ).fetchone()[0]
            == 1
        )

    assert path.stat().st_mode & 0o777 == 0o600
    assert db.db.stat().st_mode & 0o777 == 0o600
    assert db.root.stat().st_mode & 0o777 == 0o700
    assert db.add(info(2), pcm) is None


def test_exact_pre_recording_roll_removed_without_changing_live_asr(tmp_path):
    import dictation as a

    rec = a.AudioRecorder(queue.Queue())
    rec.process = Mock()
    rec.process.poll.return_value = None
    before = struct.pack("<h", 913) * (a.FRAME_BYTES // 2)
    speech = struct.pack("<h", 713) * (a.FRAME_BYTES // 2)
    for _ in range(25):
        rec._handle_frame(before, True, 0.1)
    s = session(2)
    rec.start(s)
    for _ in range(9):
        rec._handle_frame(speech, True, 0.1)
    rec.stop_session()
    full, target = rec.out_queue.get_nowait()
    trim = s.training_trim.pop(id(full))
    assert target is s and trim == 25 * a.FRAME_BYTES
    assert full == before * 25 + speech * 9
    db = ds(tmp_path)
    c = d.Collector(db)
    try:
        c.enable(True)
        save(c, s, full, trim)
        assert not db.list()
        c.finish(s)
        c.tasks.join()
        row = db.list()[0]
        assert row["pcm_sha256"] == hashlib.sha256(speech * 9).hexdigest()
        assert (
            row["preroll_trimmed_ms"] == 25 * a.FRAME_MS
            and row["duration_ms"] == 9 * a.FRAME_MS
        )
    finally:
        c.close()


def test_first_auto_cut_and_following_cut_privacy(tmp_path):
    import dictation as a

    rec = a.AudioRecorder(queue.Queue(), silence_ms=660)
    rec.process = Mock()
    rec.process.poll.return_value = None
    seed = bytes([1]) * a.FRAME_BYTES
    voice = bytes([4]) * a.FRAME_BYTES
    silence = bytes(a.FRAME_BYTES)
    for _ in range(40):
        rec._handle_frame(seed, False, 0.01)
    s = session()
    rec.start(s)
    for _ in range(10):
        rec._handle_frame(voice, True, 0.2)
    for _ in range(35):
        rec._handle_frame(silence, False, 0.01)
    first, _ = rec.out_queue.get_nowait()
    trim = s.training_trim[id(first)]
    assert trim == 37 * a.FRAME_BYTES
    assert first[:trim] == seed * 37 and seed not in first[trim:]
    for _ in range(20):
        rec._handle_frame(voice, True, 0.2)
    rec.stop_session()
    final, _ = rec.out_queue.get_nowait()
    assert s.training_trim[id(final)] == 0 and seed not in final


def test_gold_requires_review_revisions_protection_and_expiry(tmp_path):
    db = ds(tmp_path)
    db.set_enabled(True)
    pending = db.add(info(1), wave(1))
    yes = db.add(info(2), wave(2))
    excluded = db.add(info(3), wave(3))
    with pytest.raises(ValueError):
        db.review(yes, "confirmed", "猜测正确")
    with pytest.raises(d.StorageError):
        db.export()
    db.review(yes, "confirmed", "经人工试听的逐字文本", True)
    db.review(yes, "pending")
    db.review(excluded, "excluded")
    with db.connect() as conn:
        conn.execute("UPDATE samples SET created_at=?", (NOW - d.RETENTION - 1,))
    db.prune_expired()
    assert (
        pending not in [r["id"] for r in db.list()]
        and not (db.audio / (pending + ".flac")).exists()
    )
    assert db.audio_path(yes).is_file() and db.audio_path(excluded).is_file()
    assert db.list()[0]["protected"] == 1
    with db.connect() as conn:
        assert (
            conn.execute(
                "SELECT decision FROM revisions WHERE sample_id=? ORDER BY revision",
                (yes,),
            ).fetchall()[0][0]
            == "confirmed"
        )
    db.delete_explicit(excluded)
    assert not db.list("excluded")


def test_quota_removes_only_own_pending_and_stops_if_protected(tmp_path):
    db = ds(tmp_path)
    db.set_enabled(True)
    a = db.add(info(1), wave(1))
    b = db.add(info(2), wave(2))
    db.review(b, "confirmed", "实际说的是词语", True)
    outside = tmp_path / "keep.me"
    outside.write_bytes(b"user")
    unknown = db.root / "do-not-delete"
    unknown.write_bytes(b"user")
    db.limit = db.used_bytes() - 1
    with db.connect() as conn:
        db._room(conn, 0)
    assert not (db.audio / (a + ".flac")).exists()
    assert (
        db.audio_path(b).exists()
        and outside.read_bytes() == unknown.read_bytes() == b"user"
    )
    db.limit = 1
    with pytest.raises(d.StorageError):
        with db.connect() as conn:
            db._room(conn, 0)
    assert db.audio_path(b).exists()


def test_export_gold_only_session_time_split_duplicate_guard_and_hashes(tmp_path):
    db = ds(tmp_path)
    db.set_enabled(True)
    offset = next(
        j
        for j in range(1, 100)
        if d.stable_split(NOW + j * 1800) != d.stable_split(NOW)
    )
    s0 = db.add(info(), wave(1))
    s0b = db.add(info(), wave(2))
    sx = db.add(info(offset), wave(3))
    dx = db.add(info(offset + 100), wave(4))
    hidden = db.add(info(5), wave(5))
    db.review(s0, "confirmed", "这是实际说话原文", True)
    db.review(s0b, "confirmed", "同一轮另一个词", True)
    db.review(sx, "confirmed", "另一个时间段", True)
    db.review(dx, "confirmed", "这 是实际说话原文！", True)
    dest, m = db.export()
    assert dest.stat().st_mode & 0o777 == 0o700
    assert m["counts"] in ({"train": 2, "validation": 1}, {"train": 1, "validation": 2})
    assert m["skipped_duplicate_text"] == 1 and "original_32_holdout" in m
    assert len(m["samples"]) == 3 and hidden not in {r["id"] for r in m["samples"]}
    a, b = [r for r in m["samples"] if r["session_id"] == info()["session_id"]]
    assert a["split"] == b["split"]
    for k, v in m["file_sha256"].items():
        p = dest / k
        assert p.stat().st_mode & 0o777 == 0o600
        assert hashlib.sha256(p.read_bytes()).hexdigest() == v
        for doc in map(json.loads, p.read_text().splitlines()):
            assert set(doc) == {"audio", "text"} and Path(doc["audio"]).is_absolute()
            assert doc["text"].startswith("language Chinese<asr_text>")
            assert "模型猜测" not in doc["text"]


def test_mount_and_symlink_guards(tmp_path):
    missing = tmp_path / "disk"
    missing.mkdir()
    db = d.Dataset(missing / "corpus", mount=missing, reserve=0)
    with pytest.raises(d.StorageError):
        db.set_enabled(True)
    assert not db.root.exists()
    db = ds(tmp_path)
    db.set_enabled(True)
    ident = db.add(info(1), wave(2))
    path = db.audio_path(ident)
    path.unlink()
    outside = tmp_path / "foreign"
    outside.write_bytes(b"x")
    path.symlink_to(outside)
    with pytest.raises(d.StorageError):
        db.audio_path(ident)
    assert outside.read_bytes() == b"x"
    db.root.chmod(0o755)
    with pytest.raises(d.StorageError):
        db.enabled()


def test_nonblocking_writer_cancel_before_publish(tmp_path):
    entered = threading.Event()
    continue_encoding = threading.Event()

    def encoder(pcm):
        entered.set()
        assert continue_encoding.wait(3)
        return d.encode_pcm(pcm)

    db = ds(tmp_path, encoder=encoder)
    c = d.Collector(db)
    c.enable(True)
    try:
        s = session()
        save(c, s, wave(1))
        c.finish(s)
        assert entered.wait(2)
        # The encoder is still running, whereas another session starts immediately.
        s2 = session(2)
        save(c, s2, wave(2))
        s.cancelled.set()
        continue_encoding.set()
        c.tasks.join()
        assert not db.list()
        c.finish(s2)
        c.tasks.join()
        assert len(db.list()) == 1
    finally:
        continue_encoding.set()
        c.close()


def test_native_settings_ui_review_and_existing_prefs(tmp_path, monkeypatch):
    import dictation as app
    from dictation_settings import SettingsDialog
    from dictation_training_ui import ReviewDialog

    if not app.Gtk.init_check()[0]:
        pytest.skip("use local Broadway test display")
    db = ds(tmp_path)
    c = d.Collector(db)
    prefs = app.PrefsStore(tmp_path / "prefs.json")
    prefs.update_settings({"llm_polish": {"wait_ms": 5000}})
    orig = prefs.path.read_bytes()

    class Helper:
        pass

    dummy = app.DictationApplication.__new__(app.DictationApplication)
    dummy._asr_busy = lambda: False
    dummy._settings_open = False
    dummy._asr_unloading = False
    dummy.bubble = None
    dummy.prefs = prefs
    dummy.learner = None
    dummy.corpus = c
    dummy._recording_defaults = dict(
        silence_ms=1200, drain_ms=450, asr_idle_seconds=60, asr_device="auto"
    )

    def pump(pred):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            while app.GLib.MainContext.default().iteration(False):
                pass
            if pred():
                return
            time.sleep(0.005)
        assert pred()

    def review(dialog):
        pump(lambda: not dialog.working)
        assert len(dialog.rows) == 1 and not dialog.verified.get_active()
        assert (
            dialog.gold.get_buffer().get_text(
                dialog.gold.get_buffer().get_start_iter(),
                dialog.gold.get_buffer().get_end_iter(),
                True,
            )
            == ""
        )
        dialog.gold.get_buffer().set_text("用户真正读出的字")
        dialog.verified.set_active(True)
        dialog.confirm_button.clicked()
        assert not db.list("confirmed")
        from unittest.mock import Mock
        import dictation_training_ui as training_ui

        playback = Mock()
        playback.wait.return_value = 0
        playback.poll.return_value = 0
        monkeypatch.setattr(training_ui.subprocess, "Popen", lambda *_a, **_k: playback)
        dialog._play()
        pump(lambda: dialog.heard_id == dialog.selected)
        dialog.verified.set_active(True)
        dialog.confirm_button.clicked()
        pump(lambda: not dialog.working and len(dialog.rows) == 0)
        assert db.list("confirmed")[0]["gold"] == "用户真正读出的字"
        return app.Gtk.ResponseType.CLOSE

    def edit(dialog):
        page = dialog.corpus_page
        pump(lambda: not page.working)
        assert not page.enable.get_active() and not db.root.exists()
        page.enable.set_active(True)
        assert not c.enabled and not db.root.exists()
        page.commit_enable()
        pump(lambda: not page.working and c.enabled)
        s = session()
        save(c, s, wave())
        c.finish(s)
        c.tasks.join()
        page.review_button.clicked()
        pump(lambda: not page.working)
        page.enable.set_active(False)
        pump(lambda: not page.working and not c.enabled)
        return False

    monkeypatch.setattr(ReviewDialog, "run", review)
    monkeypatch.setattr(SettingsDialog, "edit", edit)
    try:
        dummy._show_settings()
        assert prefs.path.read_bytes() == orig
        assert not dummy._settings_open and not db.enabled()
    finally:
        c.close()


def test_trainer_precreated_parent_is_not_opt_in(tmp_path):
    db = ds(tmp_path)
    db.root.mkdir(mode=0o700)
    (db.root / "trainer").mkdir(mode=0o700)
    assert not db.enabled() and not db.list() and db.stats()["confirmed"] == 0
    assert not db.db.exists()
    db.set_enabled(True)
    assert db.enabled()
    assert (db.root / "trainer").is_dir()


def test_frozen_export_consent_revision_gate(tmp_path):
    db = ds(tmp_path)
    db.set_enabled(True)
    ident = db.add(info(), wave())
    db.review(ident, "confirmed", "真实逐字稿", True)
    dest, meta = db.export()
    assert db.assert_export_current(meta)
    forged = json.loads(json.dumps(meta))
    forged["samples"][0]["gold"] = "伪造的同版本标签"
    with pytest.raises(d.StorageError):
        db.assert_export_current(forged)
    db.review(ident, "pending")
    with pytest.raises(d.StorageError):
        db.assert_export_current(meta)
    db.review(ident, "confirmed", "改正后的真实逐字稿", True)
    with pytest.raises(d.StorageError):
        db.assert_export_current(meta)
    _, good = db.export()
    assert db.assert_export_current(good)
    db.delete_explicit(ident)
    with pytest.raises(d.StorageError):
        db.assert_export_current(good)
    assert dest.is_dir()  # frozen files retained until explicitly managed


def test_capacity_failure_pauses_capture_until_explicit_resume(tmp_path):
    db = ds(tmp_path)
    c = d.Collector(db)
    try:
        c.enable(True)
        db.limit = 1
        s = session()
        save(c, s, wave())
        c.finish(s)
        c.tasks.join()
        assert not c.enabled and not db.enabled() and "采集已暂停" in c.status
        db.limit = d.LIMIT
        c.enable(True)
        s = session(1)
        save(c, s, wave(1))
        c.finish(s)
        c.tasks.join()
        assert c.enabled and len(db.list()) == 1
    finally:
        c.close()


def test_cancel_settings_never_enables_capture(tmp_path, monkeypatch):
    import dictation as a
    from dictation_settings import SettingsDialog

    if not a.Gtk.init_check()[0]:
        pytest.skip("isolated GTK display required")
    db = ds(tmp_path)
    c = d.Collector(db)
    prefs = a.PrefsStore(tmp_path / "prefs.json")
    defaults = dict(
        silence_ms=1200, drain_ms=450, asr_idle_seconds=60, asr_device="auto"
    )
    dialog = SettingsDialog(None, prefs, defaults, corpus=c)
    try:

        def fake_run():
            dialog.corpus_page.enable.set_active(True)
            assert not c.enabled and not db.root.exists()
            return a.Gtk.ResponseType.CANCEL

        monkeypatch.setattr(dialog, "run", fake_run)
        # Initial async stats must complete only on the private test display.
        end = time.monotonic() + 3
        while dialog.corpus_page.working and time.monotonic() < end:
            while a.GLib.MainContext.default().iteration(False):
                pass
            time.sleep(0.005)
        assert not dialog.edit()
        assert not c.enabled and not db.root.exists()
    finally:
        dialog.destroy()
        c.close()


def test_ended_session_finalizes_without_global_queue_join_or_next_session_loss(
    tmp_path,
):
    import dictation as a

    db = ds(tmp_path)
    collector = d.Collector(db)
    app = a.DictationApplication.__new__(a.DictationApplication)
    app.corpus = collector
    old = session(1)
    new = session(2)
    try:
        collector.enable(True)
        collector.begin(old)
        old.training_pending = 1
        app._end_training_session(old)
        assert old.training_ended and not old.training_finished
        collector.begin(new)
        assert old.training_id in collector.active
        collector.offer(old, wave(1), 0, "raw", "local", "candidate", "saved", "ok")
        app._maybe_finish_training_session(old, consumed=True)
        collector.tasks.join()
        assert (
            old.training_finished
            and len(db.list()) == 1
            and db.list()[0]["session_id"] == old.training_id
        )
        app._maybe_finish_training_session(old, ended=True)  # idempotent
        collector.offer(new, wave(2), 0, "raw", "local", "candidate", "sent", "off")
        new.cancelled.set()
        collector.cancel(new)
        app._end_training_session(new)
        assert len(db.list()) == 1
    finally:
        collector.close()


def test_uncertain_delivery_preserves_opted_in_raw_clip_without_gold_or_realtime_text(tmp_path):
    db = ds(tmp_path)
    c = d.Collector(db)
    try:
        c.enable(True)
        sample_session = session(14)
        pcm = wave(14)
        c.begin(sample_session)
        c.offer(sample_session, pcm, 0, "原始语音识别", "实时纠错",
                "候选不得进入训练", "uncertain", "ok", segment_index=2)
        c.finish(sample_session)
        c.tasks.join()
        row = db.list()[0]
        assert row["raw"] == "原始语音识别"
        assert row["delivery"] == "saved" and row["delivery_outcome"] == "uncertain"
        assert row["segment_index"] == 2
        assert row["after_rules"] == row["candidate"] == row["delivered"] == row["gold"] == ""
        assert row["pcm_sha256"] == hashlib.sha256(pcm).hexdigest()
        assert row["review_status"] == "pending"
        assert row["gold_revision"] == 0
    finally:
        c.close()


def test_batch_staged_raw_keeps_normally_sealed_previous_session_during_quick_start(tmp_path):
    db=ds(tmp_path);c=d.Collector(db)
    try:
        c.enable(True)
        first=session(25);second=session(26)
        old_audio=wave(25)
        c.begin(first);c.offer(first,old_audio,0,"旧会话原始转写",delivery="saved",segment_index=1)
        first.finish_enqueued=True  # real stop watermark, LLM still processing
        c.begin(second)
        assert first.training_id in c.active and second.training_id in c.active
        c.finalize_delivery(first,"attempted")
        c.finish(first)
        c.cancel(second);c.tasks.join()
        r=db.list()[0]
        assert r["raw"]=="旧会话原始转写" and r["delivery_outcome"]=="uncertain"
        assert r["pcm_sha256"]==hashlib.sha256(old_audio).hexdigest()
        assert r["gold"]=="" and r["candidate"]==""
    finally:c.close()


def test_interrupted_capture_never_enters_training(tmp_path):
    db = ds(tmp_path)
    c = d.Collector(db)
    try:
        c.enable(True)
        s = session()
        save(c, s, wave())
        s.mic_interrupted = True
        c.finish(s)
        c.tasks.join()
        assert not db.list() and not c.active and not c.waiting
    finally:
        c.close()
