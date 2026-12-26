"""Exercise real application queue, pair, stop, copy and raw-corpus paths without hardware."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock
import queue
import threading
import time

import dictation as d
import dictation_polish as p
from test_dictation import app


def harness(monkeypatch, texts):
    a = app()
    a.segments = queue.Queue()
    a.session.segment_mode = "pair"
    a.asr = Mock()
    a.asr.transcribe.side_effect = texts
    a.asr_lock = threading.Lock()
    a.x11.window_class.return_value = "Code"
    a._polish_slots = threading.BoundedSemaphore(2)
    a.polisher = Mock()
    a.prefs = Mock()
    a.prefs.get.return_value = {
        **p.DEFAULT_PREFS,
        "persist_text_history": False,
        "llm_polish": {
            **p.DEFAULT_PREFS["llm_polish"],
            "enabled": True,
            "segment_mode": "pair",
            "wait_ms": 100,
        },
    }
    a._paste_text = Mock(return_value=True)
    a.corpus = Mock()
    a._on_session_finished = Mock(
        side_effect=lambda session: setattr(a, "closed", True)
    )
    monkeypatch.setattr(d, "GLib", NS(idle_add=lambda f, *args: f(*args)))
    return a


def put(a, session, num):
    # Allocate independent fake PCM buffers with known source identities.
    for n in range(num):
        pcm = bytes([n + 1, 32]) * 64
        session.training_trim[id(pcm)] = n
        session.segment_counter += 1
        session.training_order[id(pcm)] = session.segment_counter
        session.training_pending += 1
        a.segments.put((pcm, session))


def test_three_segments_only_two_pair_calls_and_once_each_commit_raw_not_candidate(
    monkeypatch,
):
    spoken = ["项目设计已经核对。", "接着进行频率饭真。", "最后保存测试结果。"]
    corrected = spoken[1].replace("饭真", "仿真")
    a = harness(monkeypatch, spoken)
    a.polisher.polish_pair.side_effect = [
        (spoken[0], corrected, "ok"),
        (corrected, spoken[2], "ok"),
    ]
    put(a, a.session, 3)
    a._queue_session_finish(a.session)
    a._queue_session_finish(a.session)  # Idempotent end marker.
    a._transcribe_loop()
    assert a.polisher.polish_pair.call_count == 2
    a.polisher.polish.assert_not_called()
    assert [c.args[0] for c in a._paste_text.call_args_list] == [
        spoken[0],
        corrected + spoken[2],
    ]
    assert a.session.pair.flush() is None and a.session.training_pending == 0
    assert a.corpus.finish.call_count == 1 and a.segments.unfinished_tasks == 0
    assert [c.args[3] for c in a.corpus.offer.call_args_list] == spoken
    for i, c in enumerate(a.corpus.offer.call_args_list):
        assert len(c.args) == 4 and c.kwargs == {
            "delivery": "sent",
            "segment_index": i + 1,
        }
    assert corrected in a.session.context
    first, second = a.polisher.polish_pair.call_args_list
    assert first.args[:2] == tuple(spoken[:2])
    assert second.args[:2] == (corrected, spoken[2])
    assert spoken[0] in second.kwargs["context_text"]


def test_rejected_second_pair_never_undoes_first_trusted_candidate(monkeypatch):
    s = ["检查项目设置。", "这个饭真结果先检查。", "端口保留 1235。"]
    fixed = s[1].replace("饭真", "仿真")
    a = harness(monkeypatch, s)
    a.polisher.polish_pair.side_effect = [
        (s[0], fixed, "ok"),
        ("别乱改", "端口保留 1236。", "ok"),
    ]
    put(a, a.session, 3)
    a._queue_session_finish(a.session)
    a._transcribe_loop()
    assert [c.args[0] for c in a._paste_text.call_args_list] == [s[0], fixed + s[2]]
    assert a.session.training_pending == 0


def test_old_session_end_sentinel_does_not_touch_new_focus_or_cross_context(
    monkeypatch,
):
    old_text, new_text = "旧录音内容。", "新录音内容。"
    a = harness(monkeypatch, [old_text, new_text])
    old = a.session
    new = d.Session(22, segment_mode="current")
    put(a, old, 1)
    a._queue_session_finish(old)
    a.session = new
    a.x11.active_window.return_value = 22
    put(a, new, 1)
    a._queue_session_finish(new)
    a.polisher.polish.return_value = (new_text, "ok")
    finished = []

    def end(s):
        finished.append(s)
        if s is new:
            a.closed = True

    a._on_session_finished = Mock(side_effect=end)
    a._transcribe_loop()
    assert finished == [old, new]
    assert old.recognized == [old_text] and old.draft == old_text
    assert new.recognized == [new_text] and new.draft == ""
    assert [c.args[0] for c in a._paste_text.call_args_list] == [new_text]
    assert len(a.polisher.polish.call_args_list) == 1
    assert not a.polisher.polish.call_args.kwargs["context_text"]
    assert old.training_pending == new.training_pending == 0


def test_cancel_inflight_pair_retains_no_output_or_corpus_and_counts_once(monkeypatch):
    a = harness(monkeypatch, [])
    a._pending_stop_gen = 0
    a.recorder = Mock()
    a.session_active = True
    a.session.training_pending = 2
    entered = threading.Event()
    finished = threading.Event()

    def late(*args, **kwargs):
        entered.set()
        finished.wait(2)
        return "迟到第一段。", "迟到第二段。", "ok"

    a.polisher.polish_pair.side_effect = late
    first = d.PendingUtterance(
        b"aa",
        0,
        1,
        "原始第一段。",
        "原始第一段。",
        "原始第一段。",
        "awaiting_pair",
        0,
        0,
        "Code",
        (),
        False,
    )
    second = replace(
        first,
        pcm=b"bb",
        trim=1,
        ordinal=2,
        raw="原始第二段。",
        local="原始第二段。",
        final="原始第二段。",
        work_id="unique-second",
    )
    a._process_pair(a.session, first, a.prefs.get()["llm_polish"])
    t = threading.Thread(
        target=a._process_pair, args=(a.session, second, a.prefs.get()["llm_polish"])
    )
    t.start()
    assert entered.wait(0.5)
    a.cancel_recording()
    t.join(0.5)
    assert not t.is_alive()
    finished.set()
    assert a.session.training_pending == 0 and a.session.pair.flush() is None
    a._paste_text.assert_not_called()
    a.corpus.offer.assert_not_called()
    assert not a.session.recognized and a.session.review.copy_candidate() is None


def test_single_pending_stop_falls_back_and_commit_only_once(monkeypatch):
    a = harness(monkeypatch, [])
    s = a.session
    s.training_pending = 1
    item = d.PendingUtterance(
        b"aa",
        0,
        1,
        "单段识别。",
        "单段识别。",
        "单段识别。",
        "awaiting_pair",
        0,
        0,
        "Code",
        (),
        False,
    )
    s.pair.push(item)
    a._polish_once = Mock(side_effect=RuntimeError("synthetic"))
    a._finish_transcribed_session(s)
    a._commit_utterance(
        s, item
    )  # same work_id already claimed, must not consume/replay
    assert [c.args[0] for c in a._paste_text.call_args_list] == [item.final]
    assert s.training_pending == 0
    assert a.corpus.offer.call_count == 1


def test_final_review_real_session_hook_does_not_dispatch_or_store_training_result(
    monkeypatch,
):
    a = harness(monkeypatch, [])
    a._on_session_finished = Mock()
    s = a.session
    text1, text2 = "项目设计已经核对。", "接着做回归测试。"
    s.review.record(text1, text1, text1, "off", "sent")
    s.review.record(text2, text2, text2, "off", "sent")
    a.prefs.get.return_value["llm_polish"]["final_review"] = True
    refined = text1.replace("。", "，") + text2
    a.polisher.review.return_value = (refined, "ok")
    a._copy_recognized_text = Mock()
    a._finish_transcribed_session(s)
    until = time.monotonic() + 1
    while s.review_pending and time.monotonic() < until:
        time.sleep(0.01)
    assert s.review.copy_candidate() == (refined, "ok")
    a._paste_text.assert_not_called()
    a.corpus.offer.assert_not_called()
    a._copy_recognized_text.assert_not_called()
    a._copy_review_candidate(s)
    a._copy_recognized_text.assert_called_once_with(refined)


def test_missing_asr_chunk_disallows_misleading_full_document_review():
    s = d.Session(1).review
    s.record("第一句。", "第一句。", "第一句。", "ok", "sent")
    s.mark_incomplete()
    assert s.snapshot() is None and s.outcome == "incomplete"


def test_focus_change_retains_pair_output_in_order_for_manual_copy(monkeypatch):
    s = ["第一段完整的文字。", "第二段继续说下去。"]
    a = harness(monkeypatch, s)
    a.polisher.polish_pair.return_value = (*s, "ok")
    a.x11.active_window.return_value = 99
    put(a, a.session, 2)
    a._queue_session_finish(a.session)
    a._transcribe_loop()
    a._paste_text.assert_not_called()
    assert a.session.recognized == s and a.session.draft == "".join(s)
    assert a.pending_text == "".join(s)
    assert all(x.kwargs["delivery"] == "saved" for x in a.corpus.offer.call_args_list)


def test_recording_chord_is_not_user_edit_but_plain_primary_is():
    def bits(*pressed):
        b = bytearray(32)
        for k in pressed:
            b[k // 8] |= 1 << (k % 8)
        return bytes(b)

    groups = (frozenset({37, 105}), frozenset({65}))
    assert not d._watch_requires_save(bits(37), bits(37, 65), groups)
    assert d._watch_requires_save(bits(37), bits(37, 65, 40), groups)
    assert d._watch_requires_save(bits(), bits(65), ())


def test_timing_reports_hidden_queue_wait_and_no_gpu_overlap(monkeypatch, capsys):
    import re

    spoken = ["项目设计已经核对。", "接着做回归测试。", "最后确认通过。"]
    a = harness(monkeypatch, spoken)
    trace = []
    it = iter(spoken)

    def asr(*args, **kwargs):
        n = len([x for x in trace if x.startswith("ASR")]) + 1
        trace.append(f"ASR{n}")
        time.sleep(0.003)
        return next(it)

    def pair(previous, current, *args, **kwargs):
        trace.append("pair-start")
        time.sleep(0.015)
        trace.append("pair-finish")
        return previous, current, "ok"

    a.asr.transcribe.side_effect = asr
    a.polisher.polish_pair.side_effect = pair
    put(a, a.session, 3)
    # Synthetic arrival timestamps; no PCM contents in diagnostics.
    for pcm, session in list(a.segments.queue):
        session.queued_at[id(pcm)] = time.monotonic()
    a._queue_session_finish(a.session)
    a._transcribe_loop()
    assert trace == [
        "ASR1",
        "ASR2",
        "pair-start",
        "pair-finish",
        "ASR3",
        "pair-start",
        "pair-finish",
    ]
    metrics = re.findall(
        r"segment=(\d+) mode=pair queue_wait=(\d+)ms asr_lock_wait=(\d+)ms post_asr=(\d+)ms dispatch=(\d+)ms queued_to_dispatch=(\d+)ms",
        capsys.readouterr().out,
    )
    assert len(metrics) == 3
    # Segment 3 waited behind the earlier 15ms pair call. No synthetic
    # claim of actual GPU speed; this checks stage attribution only.
    assert int(metrics[2][1]) >= 15
    assert int(metrics[0][3]) >= 12
    assert all(int(row[-1]) >= int(row[1]) for row in metrics)


def test_stop_two_ready_after_polish_timeout_one_transaction_preserves_sources(monkeypatch):
    words = ["第一段测试文字。", "第二段末尾文字。"]
    a = harness(monkeypatch, words)
    a.prefs.get.return_value["persist_text_history"] = True
    history = Mock()
    monkeypatch.setattr(d, "append_history", history)
    order = []

    def pair(_p, old, new, cfg, *args, **kwargs):
        assert a._paste_text.call_count == 0
        order.append("polish-timeout")
        assert (old, new) == tuple(words)
        return old, new, "timeout", 5000

    def paste(text, *_):
        order.append("paste")
        assert text == "".join(words)
        a._last_paste_reason = "selection_payload_served_unverified"
        return True

    monkeypatch.setattr(d, "run_pair_review", pair)
    a._paste_text.side_effect = paste
    put(a, a.session, 2)
    a._queue_session_finish(a.session)
    a._transcribe_loop()
    assert order == ["polish-timeout", "paste"]
    assert a._paste_text.call_count == 1
    assert a.session.recognized == words and not a.session.unsent_parts
    assert [c.args[0] for c in history.call_args_list] == words
    assert [c.kwargs["delivery"] for c in history.call_args_list] == ["sent", "sent"]
    assert [c.args[3] for c in a.corpus.offer.call_args_list] == words
    assert [c.kwargs["segment_index"] for c in a.corpus.offer.call_args_list] == [1, 2]
    assert a.session.training_pending == 0 and a.corpus.finish.call_count == 1


def test_previous_uncertain_never_replayed_tail_only_definitely_unsent(monkeypatch):
    words = ["此前已尝试输入。", "第二段尚未输入。", "最后一句也保留。"]
    a = harness(monkeypatch, words)
    a.prefs.get.return_value["persist_text_history"] = True
    history = Mock()
    monkeypatch.setattr(d, "append_history", history)
    a.polisher.polish_pair.side_effect = lambda past, cur, *args, **kwargs: (past, cur, "ok")

    def ambiguous(text, *_):
        assert text == words[0]
        a._last_paste_reason = "clipboard_delivery_unconfirmed"
        return False

    a._paste_text.side_effect = ambiguous
    put(a, a.session, 3)
    a._queue_session_finish(a.session)
    a._transcribe_loop()
    a._paste_text.assert_called_once()
    assert a.session.recognized == words
    assert a.session.uncertain_delivery is True
    assert a.session.unsent_parts == words[1:]
    assert a.pending_text == "".join(words[1:])
    assert [c.kwargs["delivery"] for c in history.call_args_list] == ["uncertain", "saved", "saved"]
    # Uncertain is not a learning success; preserve the source raw/audio for later review.
    assert history.call_args_list[0].args[2] == ""
    assert [c.args[3] for c in a.corpus.offer.call_args_list] == words
    assert [c.kwargs["delivery"] for c in a.corpus.offer.call_args_list] == ["uncertain", "saved", "saved"]
    assert a.session.training_pending == 0


def test_last_only_segment_no_pair_transaction_or_replay(monkeypatch):
    words = ["仅有末尾这一句。"]
    a = harness(monkeypatch, words)
    a.polisher.polish.return_value = (words[0], "ok")
    put(a, a.session, 1)
    a._queue_session_finish(a.session)
    a._transcribe_loop()
    a.polisher.polish_pair.assert_not_called()
    a._paste_text.assert_called_once()
    assert a._paste_text.call_args.args[0] == words[0]
    assert a.session.recognized == words and a.session.training_pending == 0
    assert a.corpus.offer.call_count == 1
