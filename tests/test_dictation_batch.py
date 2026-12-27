"""Character batching and real application's ASR/worker/stop entry points.

Only synthetic text/PCM and fake delivery. No user files, microphone, model,
GPU or real clipboard. Independent X11/browser tests verify delivery separately.
"""
from threading import Event, Thread
from unittest.mock import Mock
import time
import pytest

import dictation as d
import dictation_polish as p
from dictation_batch import BatchSession, Piece, Result, join_text, HARD_BATCH_CHARS
from test_dictation_pair_integration import harness, put


def spin_until(check, timeout=2):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(.003)
    assert check(), "pipeline did not settle"


def batch_app(monkeypatch, words, chars=160, *, delivery="session"):
    a = harness(monkeypatch, words)
    a._init_batch_runtime()
    session = a.session
    session.segment_mode = "batch"
    session.batch = BatchSession(chars)
    session.batch_cfg = {**p.DEFAULT_PREFS["llm_polish"], "enabled": True,
                         "wait_ms": 120, "segment_mode": "batch"}
    session.batch_delivery = delivery
    a._batch_register(session)
    a.prefs.get.return_value["persist_text_history"] = True
    a.prefs.get.return_value["llm_polish"] = session.batch_cfg
    a._on_session_finished = Mock()
    # New persistent session delivery is tested separately on real X11.
    paste = Mock(return_value=True)
    def dispatch(*args, **kwargs):
        a._last_paste_reason = "clipboard_paste_attempted_unverified"
        return paste(*args, **kwargs)
    a._paste_text = dispatch
    a._paste_session_text = dispatch
    a._fixture_paste = paste
    history = Mock()
    monkeypatch.setattr(d, "append_history", history)
    a._fixture_history = history
    a.polisher.polish_batch.side_effect = lambda text,*args,**kw: (text,"ok")
    return a


def workers(a, *, polish=True):
    ts = [Thread(target=a._transcribe_loop,daemon=True)]
    if polish:
        ts.append(Thread(target=a._batch_polish_loop,daemon=True))
    for t in ts:t.start()
    return ts


def close(a, ts):
    a.closed = True
    for t in ts:t.join(.7)


def test_accumulator_raw_exact_ranges_and_english_boundaries():
    b=BatchSession(160)
    pieces=[Piece(1,"English","English"), Piece(2,"words","words"),
            Piece(3,"。"+"真实源文字"*30,"。"+"真实源文字"*30)]
    jobs=[]
    for part in pieces:jobs.extend(b.add(part))
    jobs.extend(b.seal())
    # Can resolve out of order, never change resulting source order.
    for j in reversed(jobs):assert b.resolve(Result(j,j.local,"ok"))
    ready=b.take_ready()
    assert [p.ordinal for r in ready for p in r.job.pieces]==[1,2,3]
    assert "".join(p.raw for r in ready for p in r.job.pieces)=="".join(p.raw for p in pieces)
    assert join_text(r.text for r in ready).startswith("English words")
    assert b.take_ready() is None and not b.resolve(Result(j,j.local,"late"))
    b2=BatchSession(160)
    oversized="超长源片段"*(HARD_BATCH_CHARS//4+10)
    j=b2.add(Piece(1,oversized,oversized))[0]
    assert not j.eligible and j.local==oversized
    b2.cancel()
    assert not b2.resolve(Result(j,j.local,"late"))


def test_short_three_acoustic_pieces_zero_requests_until_stop_then_one(monkeypatch):
    words=["先检查版图。","然后验证时序。","最后保存文档。"]
    a=batch_app(monkeypatch, words)
    ts=workers(a)
    try:
        put(a,a.session,len(words)); a.segments.join()
        assert a.asr.transcribe.call_count==3 and not a.polisher.polish_batch.called
        assert not a._fixture_paste.called
        assert [x.args[3] for x in a.corpus.offer.call_args_list]==words
        t=time.monotonic();a._queue_session_finish(a.session)
        spin_until(lambda: a._on_session_finished.called)
        elapsed=time.monotonic()-t
        assert a.polisher.polish_batch.call_count==1
        assert a._fixture_paste.call_count==1
        assert a._fixture_paste.call_args.args[0]=="".join(words)
        assert a.session.recognized==["".join(words)]
        assert len(a._fixture_history.call_args_list)==1
        sources=a._fixture_history.call_args.kwargs["source_parts"]
        assert [x["ordinal"] for x in sources]==[1,2,3]
        assert [x["raw_offset"] for x in sources]==[0,len(words[0]),len(words[0])+len(words[1])]
        assert a.corpus.finish.call_count==1 and a.session.training_pending==0
        assert elapsed<1.0
    finally:close(a,ts)


def test_long_asr_independent_while_model_waits_and_final_once(monkeypatch):
    words=[
        "今天先把这个标准单元的版图重新检查一遍，确认接触孔与电源线的相对位置满足最小间距的要求。"
        ,"接着检查模拟时序的全部边界情况，保留每一项工艺角验证结果，最后对照报告的数据进行记录。"
        ,"然后生成另一组测试向量验证逻辑行为是否正确，避免把不同条件下获得的结果误当成同一类测量。"
        ,"最后保存完整的验证日志和参数，保证每个人都能按同样的脚本重新运行并得到完全一致的记录。"
    ]
    a=batch_app(monkeypatch,words,80)
    entered=Event();release=Event()
    def polish(text,*args,**kwargs):
        entered.set()
        release.wait(.3)
        return text,"ok"
    a.polisher.polish_batch.side_effect=polish
    a.session.batch_cfg["wait_ms"]=500
    ts=workers(a)
    try:
        put(a,a.session,len(words))
        assert entered.wait(1)
        # ASR drains even while the first LLM result is deliberately held.
        spin_until(lambda: a.asr.transcribe.call_count==len(words))
        assert not release.is_set() and not a._fixture_paste.called
        a.segments.join();a._queue_session_finish(a.session);release.set()
        spin_until(lambda: a._on_session_finished.called)
        assert a.polisher.polish_batch.call_count<=2
        assert a.polisher.polish_batch.call_count>=1
        assert a._fixture_paste.call_count==1
        assert a._fixture_paste.call_args.args[0]=="".join(words)
        assert [c.args[3] for c in a.corpus.offer.call_args_list]==words
    finally:
        release.set();close(a,ts)


def test_timeout_late_result_no_rewrite(monkeypatch):
    words=["到最后一句仍然保留原文字。"]
    a=batch_app(monkeypatch,words)
    release=Event();late=Event()
    def polish(text,*args,**kwargs):
        release.wait(.5);late.set();return "迟到的新内容。","ok"
    a.polisher.polish_batch.side_effect=polish
    a.session.batch_cfg["wait_ms"]=70
    ts=workers(a)
    try:
        put(a,a.session,1);a._queue_session_finish(a.session)
        spin_until(lambda:a._on_session_finished.called)
        assert a._fixture_paste.call_args.args[0]==words[0]
        release.set();assert late.wait(1)
        assert a._fixture_paste.call_count==1
        assert a.session.recognized==words
        assert a._fixture_history.call_args.args[3]=="timeout"
    finally:release.set();close(a,ts)


def test_focus_changed_deliberately_saves_only_this_session(monkeypatch):
    words=["第一句准备完成。","第二句不要遗漏。"]
    a=batch_app(monkeypatch,words)
    a.x11.active_window.return_value=99
    ts=workers(a)
    try:
        put(a,a.session,2);a._queue_session_finish(a.session)
        spin_until(lambda:a._on_session_finished.called)
        assert not a._fixture_paste.called
        assert a.session.unsent_parts==["".join(words)]
        a._write_clipboard.assert_called_once_with("".join(words))
        assert a._fixture_history.call_args.kwargs["delivery"]=="saved"
    finally:close(a,ts)


def test_copy_only_mode_no_clipboard_injection(monkeypatch):
    a=batch_app(monkeypatch,["完成后手动复制。"],delivery="copy")
    ts=workers(a)
    try:
        put(a,a.session,1);a._queue_session_finish(a.session)
        spin_until(lambda:a._on_session_finished.called)
        assert not a._fixture_paste.called
        assert a.session.unsent_parts==["完成后手动复制。"]
    finally:close(a,ts)


def test_cancel_late_batch_and_older_session_only_saved(monkeypatch):
    a=batch_app(monkeypatch,["旧录音已结束。","新录音继续。"])
    first=a.session
    ts=workers(a,polish=False)
    try:
        put(a,first,1);a._queue_session_finish(first)
        spin_until(lambda:first.batch.sealed)
        new=d.Session(22,segment_mode="batch",batch=BatchSession(160),
                      batch_cfg=first.batch_cfg,batch_delivery="session")
        a.session=new;a.x11.active_window.return_value=22
        a._batch_register(new)
        put(a,new,1);a._queue_session_finish(new)
        t=Thread(target=a._batch_polish_loop,daemon=True);t.start();ts.append(t)
        spin_until(lambda:a._on_session_finished.call_count==2)
        assert a._fixture_paste.call_count==1 and a._fixture_paste.call_args.args[0]=="新录音继续。"
        assert first.unsent_parts==["旧录音已结束。"] and new.unsent_parts==[]
        assert a.polisher.polish_batch.call_count==1
    finally:close(a,ts)

    a=batch_app(monkeypatch,["这次主动取消。"])
    ts=workers(a,polish=False)
    try:
        put(a,a.session,1);a._queue_session_finish(a.session)
        spin_until(lambda:a.session.batch.sealed)
        a.session.cancelled.set();a._cancel_batch(a.session)
        t=Thread(target=a._batch_polish_loop,daemon=True);t.start();ts.append(t)
        spin_until(lambda:a._batch_queue.unfinished_tasks==0)
        assert not a._fixture_paste.called and not a._fixture_history.called
    finally:close(a,ts)


def test_queue_full_keeps_every_source_in_order_without_blocking_ASR(monkeypatch):
    words=[f"这是第{i}段，"+"保持原始的测试字符和内容，"*9+"结束。" for i in range(1,10)]
    a=batch_app(monkeypatch,words,80)
    # Directly test the bounded admission path with source work, avoiding
    # synthetic ASR repeat guards on deliberately similar fixture text.
    s=a.session
    ts=[]
    try:
        for i,text in enumerate(words,1):
            w=d.PendingUtterance(b"\x01\x00"*3000,0,i,text,text,text,"off",0,1,"Code",(),True)
            s.training_pending+=1
            a._accept_batch_piece(s,w)
        assert a._batch_queue.qsize()<=4
        a._finish_transcribed_session(s)
        t=Thread(target=a._batch_polish_loop,daemon=True);t.start();ts.append(t)
        spin_until(lambda:a._on_session_finished.called)
        assert a._fixture_paste.call_count==1
        assert a._fixture_paste.call_args.args[0]=="".join(words)
        assert a.polisher.polish_batch.call_count<=4
        assert any(c.args[3]=="queue_full" for c in a._fixture_history.call_args_list)
    finally:close(a,ts)


def test_batch_polisher_single_provider_deadline_no_retry(monkeypatch):
    llm=p.LLMPolisher()
    cfg={"enabled":True}
    monkeypatch.setattr(llm,"_model_entries",lambda cfg:[{"base_url":"http://127.0.0.1:1/v1"},{"base_url":"http://127.0.0.1:2/v1"}])
    monkeypatch.setattr(llm,"_is_circuit_open",lambda key:False)
    call=Mock(side_effect=RuntimeError("fixture"))
    monkeypatch.setattr(llm,"_polish_one",call)
    deadline=time.monotonic()+1
    assert llm.polish_batch("合成口述资料",cfg,(),deadline=deadline)==("合成口述资料","failed")
    assert call.call_count==1 and call.call_args.kwargs["deadline"]==deadline
    assert call.call_args.kwargs["context_text"]==""


def test_attempted_batch_neutral_banner_and_repeat_remains_disabled_after_restore(monkeypatch):
    from test_dictation import app
    from types import SimpleNamespace as NS
    a=app()
    a.session.batch=BatchSession(160)
    a.session.segment_mode="batch"
    a.session.batch_delivery_state="attempted"
    a.error_count=0
    a.session_active=False
    a.banner=Mock()
    a.bubble=Mock()
    monkeypatch.setattr(d,"GLib",NS(timeout_add=lambda *_:None))
    d.DictationApplication._on_session_finished(a,a.session)
    assert a.bubble.set_state.call_args.args[0]=="idle"
    assert "尝试" in a.bubble.set_state.call_args.args[1]
    a.banner.show_status.assert_called_once_with("notice",0)
    fake=NS(preview="已尝试输入，请核对",mode="notice",count=0,controller=a)
    assert d.StatusBanner._label_text(fake)==fake.preview
    # Even a new session and an explicit successful clipboard restoration
    # cannot make the old batch repeatable.
    a.session=d.Session(22)
    a.last_text="不能自动重复的批次文稿"
    a._last_text_batch=True
    a._clipboard_guard=NS(dispatched=False,persistent=False)
    a._paste_text=Mock()
    a._set_tooltip_safe=Mock()
    a._repeat_last_text()
    a._paste_text.assert_not_called()
    assert "不自动重复" in a._set_tooltip_safe.call_args.args[0]


@pytest.mark.parametrize("via_wake", [False, True])
def test_paste_first_watches_for_edits_throughout_recording(monkeypatch, via_wake):
    a = batch_app(monkeypatch, [], delivery="paste")
    a.session.batch_cfg["batch_delivery"] = "paste"
    a.session_active = False
    a._asr_warming = True
    a._pending_stop_gen = 0
    a._start_input_watch = Mock()
    a.recorder = Mock()
    a._play_sound = Mock()
    a._complete_stop_after_drain = Mock()
    a._wake_stop_phrases = ("好了小鱼",)
    a.prefs.get.return_value["wake_word"] = {"auto_enter": True}
    d.GLib.timeout_add = Mock()
    a.start_recording(via_wake=via_wake)
    assert a.session.auto_enter is via_wake
    assert not a.session.enter_requested
    assert a.session_active and a.session.batch_delivery == "paste"
    a._start_input_watch.assert_called_once_with(a.session)
    a.stop_recording(0)
    assert not a.session.enter_requested
    a._start_input_watch.assert_called_once_with(a.session)


@pytest.mark.parametrize("delivery", ["copy", "paste", "session", "preview"])
def test_actual_gtk_batch_settings_roundtrip_is_opt_in(tmp_path, monkeypatch, delivery):
    from dictation_settings import SettingsDialog
    if not d.Gtk.init_check()[0]:
        pytest.skip("isolated GTK display required")
    # These dialogs are destroyed immediately, without a GTK event loop.
    # Don't leave a device discovery thread holding GTK objects across tests.
    monkeypatch.setattr("dictation_device_ui.DevicePage.refresh", lambda self: None)
    prefs=d.PrefsStore(tmp_path/"prefs.json")
    prefs.update_settings({"llm_polish":{"segment_mode":"pair","wait_ms":5000,
                                       "prewarm_on_record":True,"final_review":False}})
    defaults=dict(silence_ms=1200,drain_ms=450,asr_idle_seconds=60,asr_device="auto")
    dialog=SettingsDialog(None,prefs,defaults)
    try:
        assert dialog.segment_mode.get_active_id()=="pair"
        assert not dialog.batch_chars.get_sensitive()
        def run():
            dialog.segment_mode.set_active_id("batch")
            assert dialog.batch_chars.get_sensitive()
            assert not dialog.prewarm.get_sensitive() and not dialog.final_review.get_sensitive()
            dialog.batch_chars.set_value(160)
            dialog.batch_delivery.set_active_id(delivery)
            dialog.companion_page.auto_enter.set_active(True)
            return d.Gtk.ResponseType.OK
        monkeypatch.setattr(dialog,"run",run)
        assert dialog.edit()
        assert d.PrefsStore(tmp_path/"prefs.json").get()["wake_word"]["auto_enter"] is True
        cfg=prefs.get()["llm_polish"]
        assert cfg["batch_chars"]==160 and cfg["batch_delivery"]==delivery
        assert cfg["segment_mode"]=="batch" and cfg["wait_ms"]==5000
        assert cfg["prewarm_on_record"] is True and cfg["final_review"] is False
    finally:dialog.destroy()


def test_rules_page_manual_add_roundtrip(tmp_path, monkeypatch):
    from dictation_settings import SettingsDialog
    if not d.Gtk.init_check()[0]:
        pytest.skip("isolated GTK display required")
    monkeypatch.setattr("dictation_device_ui.DevicePage.refresh", lambda self: None)
    prefs = d.PrefsStore(tmp_path / "prefs.json")
    defaults = dict(silence_ms=1200, drain_ms=450, asr_idle_seconds=60, asr_device="auto")
    dialog = SettingsDialog(None, prefs, defaults)
    try:
        before = len(dialog.rules)
        dialog.rule_add.clicked()
        assert len(dialog.rules) == before and "识别词" in dialog.status.get_text()
        dialog.rule_pattern.set_text("测试错词")
        dialog.rule_replacement.set_text("测试正词")
        dialog.rule_add.clicked()
        assert len(dialog.rules) == before + 1
        row = list(dialog.rules)[-1]
        assert (row[0], row[1], row[2]) == (True, "测试错词", "测试正词")
        assert row[3]["literal_word"] is True
        assert dialog.rule_pattern.get_text() == "" and dialog.rule_replacement.get_text() == ""
        assert "已添加" in dialog.status.get_text()
        dialog.rule_pattern.set_text("测试错词")
        dialog.rule_replacement.set_text("新正词")
        dialog.rule_add.clicked()
        matches = [list(item) for item in dialog.rules if item[1] == "测试错词"]
        assert len(matches) == 1 and matches[0][2] == "新正词"
        assert "已更新" in dialog.status.get_text()
        monkeypatch.setattr(dialog, "run", lambda: d.Gtk.ResponseType.OK)
        assert dialog.edit()
        saved = d.PrefsStore(tmp_path / "prefs.json").get()["correction_rules"]
        rule = next(item for item in saved if item["pattern"] == "测试错词")
        assert rule["replacement"] == "新正词" and rule["enabled"] is True
        assert p.apply_correction_rules("这是测试错词。", saved) == "这是新正词。"
    finally:
        dialog.destroy()


@pytest.mark.parametrize("block", ["field", "keyboard", "cancel", "old", "before", "no_receipt"])
def test_paste_first_fast_result_before_dispatch_then_user_input(monkeypatch, block):
    from types import SimpleNamespace as NS
    a = batch_app(monkeypatch, [], delivery="paste")
    s = a.session
    s.segment_counter = 1
    s.field_id = ("app", "/one")
    a.field_focus = NS(current=s.field_id)
    s.batch.add(Piece(1, "本地稿", "本地稿"))
    job, = s.batch.seal()
    callbacks = []
    d.GLib.idle_add = lambda fn, *args: callbacks.append((fn, args))
    d.GLib.timeout_add = Mock()
    a._maybe_complete_batch(s)
    a._late_batch_ready(s, Result(job, "润色稿", "ok"))
    assert not s.pending_late_tickets and not d.GLib.timeout_add.called
    if block == "before":
        s.edited.set()
    fn, args = callbacks.pop(0)
    fn(*args)
    spin_until(lambda: a._batch_finalizing() is False)
    assert d.GLib.timeout_add.call_count == 1
    if block == "before":
        a._fixture_paste.assert_not_called()
        a._write_clipboard.assert_called_once_with("本地稿")
        s.edited.clear()  # A blocked first paste must never become an undo.
    else:
        a._fixture_paste.assert_called_once()
    if block == "field":
        a.field_focus.current = ("app", "/two")
    elif block == "keyboard":
        s.edited.set()
    elif block == "cancel":
        a.cancel_recording()
    elif block == "old":
        a.session = d.Session(22)
    a._apply_late_batch_edit(s, True)
    a.x11.undo.assert_not_called()
    a.x11.paste.assert_not_called()
    if block in ("cancel", "old"):
        a._write_clipboard.assert_not_called()
    else:
        a._write_clipboard.assert_called_with("润色稿")
    assert s.recognized == ["本地稿"] and s.watch_stop.is_set()


def test_clipboard_failure_keeps_manual_candidate(monkeypatch):
    a = batch_app(monkeypatch, [], delivery="paste")
    s = a.session
    s.edited.set()
    a._write_clipboard.side_effect = RuntimeError("unavailable")
    s.batch.add(Piece(1, "保留", "保留"))
    s.batch.seal()
    a._maybe_complete_batch(s)
    spin_until(lambda: a._on_session_finished.called)
    assert not s.clipboard_saved and s.unsent_parts == ["保留"]
    a._fixture_paste.assert_not_called()


def test_hotkey_warms_cold_gpu_while_recording_before_first_segment(monkeypatch):
    a = batch_app(monkeypatch, [], delivery="paste")
    a._apply_recording_settings = Mock()
    a._start_input_watch = Mock()
    a.recorder = Mock()
    a._play_sound = Mock()
    a._pending_stop_gen = 0
    a.asr.ensure_ready.return_value = {"backend": "rocm", "decode_warm": False}
    entered, finish = Event(), Event()
    def warm():
        entered.set()
        finish.wait(2)
        return {"warmed": True}
    a.asr.warm_decode.side_effect = warm
    try:
        a._on_hotkey()
        assert entered.wait(1)
        a.recorder.start.assert_called_once_with(a.session)
        a.asr.ensure_ready.assert_called_once_with(new_session=True)
        assert a.session_active and a._asr_warming and a.segments.empty()
        assert not a.session.recognized
        a.asr.transcribe.assert_not_called()
        a._fixture_paste.assert_not_called()
        a.corpus.offer.assert_not_called()
    finally:
        finish.set()
        spin_until(lambda: not a._asr_warming)
    assert a.asr_ready and a.asr.warm_decode.call_count == 1


@pytest.mark.parametrize("condition", ["hot", "cpu", "stopped", "cancelled", "queued", "failed"])
def test_decode_warmup_skips_or_uses_normal_inference(monkeypatch, condition):
    a = batch_app(monkeypatch, [])
    a.session_active = True
    a._asr_warming = True
    def load(*, new_session):
        assert new_session
        if condition == "stopped":
            a.session_active = False
        if condition == "cancelled":
            a.session.cancelled.set()
        if condition == "queued":
            a.segments.put((b"audio", a.session))
        return {"backend": "cpu" if condition == "cpu" else "cuda", "decode_warm": condition == "hot"}
    a.asr.ensure_ready.side_effect = load
    a.asr.warm_decode.side_effect = TimeoutError()
    a._warm_asr()
    assert a.asr_ready and not a._asr_warming and not a.asr_lock.locked()
    assert a.asr.warm_decode.call_count == int(condition == "failed")
    if condition == "queued":
        assert a.segments.get_nowait() == (b"audio", a.session)


@pytest.mark.parametrize("body", ["正文", ""])
@pytest.mark.parametrize("name", ["小雨", "小玉", "小云"])
def test_wake_stop_batch_and_late_edit(monkeypatch, body, name):
    pytest.importorskip("pypinyin")
    a = batch_app(monkeypatch, [], delivery="paste")
    s = a.session
    s.wake_stop_triggered = True
    s.wake_stop_phrases = ("好了小鱼",)
    s.segment_counter = 1
    separator = "，" if body and name != "小雨" else ""
    raw = f"{body}{separator}好了，{name}。"
    s.batch.add(Piece(1, raw, raw))
    job, = s.batch.seal()
    d.GLib.timeout_add = Mock()
    a._maybe_complete_batch(s)
    if body:
        assert a._fixture_paste.call_args.args[0] == body
        s.edited.set()
        a._late_batch_ready(s, Result(job, f"修订稿，好了，{name}。", "ok"))
        a._apply_late_batch_edit(s, True)
        a._write_clipboard.assert_called_once_with("修订稿")
    else:
        a._fixture_paste.assert_not_called()
        assert not s.recognized


def enter_app(monkeypatch, delivery="paste"):
    a = batch_app(monkeypatch, [], delivery=delivery)
    del a._paste_session_text
    s = a.session
    s.auto_enter = s.wake_stop_triggered = True
    s.wake_stop_phrases = ("好了小鱼",)
    s.focus = a.x11.focus.return_value = 11
    s.segment_counter = 1
    a.prefs.get.return_value["wake_word"] = {"auto_enter": True}
    a.prefs.get.return_value["llm_polish"]["wait_ms"] = 8000
    guard = a._clipboard_guard = Mock(generation=1)
    guard.wait_for_enter.return_value = True
    guard.owns_pending.return_value = True
    raw = "初稿，好了小玉" if delivery == "preview" else "初稿好了小玉"
    s.batch.add(Piece(1, raw, raw))
    job, = s.batch.seal()
    return a, s, guard, job


@pytest.mark.parametrize("delivery", ["paste", "session"])
def test_voice_enter_waits_for_polish_and_one_receipt(monkeypatch, delivery):
    a, s, guard, job = enter_app(monkeypatch, delivery)
    a._maybe_complete_batch(s)
    a.x11.paste.assert_not_called()
    a.x11.press_enter.assert_not_called()
    assert s.batch.resolve(Result(job, "润色稿。", "ok"))
    a._maybe_complete_batch(s)
    spin_until(lambda: s.watch_stop.is_set())
    a._maybe_complete_batch(s)
    a._try_auto_enter(s, True)
    assert guard.prepare.call_args.args[0] == "润色稿。"
    a.x11.paste.assert_called_once_with(11)
    guard.wait_for_enter.assert_called_once()
    assert guard.wait_for_enter.call_args.kwargs["timeout"] == 8.0
    a.x11.press_enter.assert_called_once_with(11, 11)
    assert not s.pending_late_tickets and s.enter_status == "sent"
    a.x11.undo.assert_not_called()


@pytest.mark.parametrize("case", [
    "off", "silence", "copy", "empty", "timeout", "guarded", "no_client", "no_receipt",
    "prefetch", "changed", "edited", "focus", "cancelled", "disabled", "new_session",
    "interrupted", "missing", "dispatch_failed", "clipboard_lost",
])
def test_voice_enter_skips_unsafe_delivery(monkeypatch, case):
    a, s, guard, job = enter_app(monkeypatch, "copy" if case == "copy" else "paste")
    if case == "off":
        s.auto_enter = False
    if case == "silence":
        s.wake_stop_triggered = False
    if case == "no_client":
        guard.target_clients.return_value = ()
    if case == "interrupted":
        s.mic_interrupted = True
    if case == "missing":
        s.segment_counter = 2
    if case == "dispatch_failed":
        a.x11.paste.return_value = False

    def during_paste(valid, inserted, timeout=None):
        assert timeout == 8.0
        if case == "edited":
            s.edited.set()
        if case == "focus":
            a.x11.focus.return_value = 22
        if case == "changed":
            guard.generation += 1
        if case == "clipboard_lost":
            guard.owns_pending.return_value = False
        if case == "cancelled":
            s.cancelled.set()
        if case == "disabled":
            a.prefs.get.return_value["wake_word"]["auto_enter"] = False
        if case == "new_session":
            a.session = d.Session(11)
        return case not in ("no_receipt", "prefetch") and valid() and inserted()

    guard.wait_for_enter.side_effect = during_paste
    result = Result(job, "正文。", case if case in ("timeout", "guarded") else "ok")
    if case == "empty":
        result = Result(job, "", "stop_phrase_only")
    s.batch.resolve(result)
    a._maybe_complete_batch(s)
    spin_until(lambda: s.watch_stop.is_set())
    a.x11.press_enter.assert_not_called()
    if case in ("empty", "copy"):
        a.x11.paste.assert_not_called()
    else:
        a.x11.paste.assert_called_once()


def test_voice_stop_runs_worker_before_enter_and_omits_command(monkeypatch):
    a = batch_app(monkeypatch, ["请检查文档，好了，小玉。"], delivery="paste")
    del a._paste_session_text
    s = a.session
    s.focus = a.x11.focus.return_value = 11
    s.auto_enter = True
    s.wake_stop_phrases = ("好了小鱼",)
    a._wake_session = a.session_active = True
    a.prefs.get.return_value["wake_word"] = {"auto_enter": True}
    a._clipboard_guard = Mock(generation=1)
    a._clipboard_guard.wait_for_enter.return_value = True
    a.polisher.polish_batch.side_effect = lambda text, *args, **kwargs: (text + "。", "ok")
    a._pending_stop_gen = 0
    a.recorder = Mock()
    a.recorder.stop_session.return_value = None
    a._play_sound = Mock()
    ts = workers(a)
    try:
        put(a, s, 1)
        a.segments.join()
        a._on_wake_stop_triggered("好了小鱼", s)
        spin_until(lambda: s.watch_stop.is_set())
        assert a.polisher.polish_batch.call_args.args[0] == "请检查文档"
        assert a._clipboard_guard.prepare.call_args.args[0] == "请检查文档。"
        a.x11.paste.assert_called_once_with(11)
        a.x11.press_enter.assert_called_once_with(11, 11)
        assert s.enter_status == "sent" and s.recognized == ["请检查文档。"]
    finally:
        close(a, ts)


@pytest.mark.parametrize("action", ["choose", "wait", "timeout", "focus", "unavailable", "cancel"])
def test_preview_only_one_transaction(monkeypatch, action):
    pytest.importorskip("pypinyin")
    a, s, guard, job = enter_app(monkeypatch, "preview")
    grab = Mock()
    grab.poll.return_value = grab.down.return_value = False
    factory = Mock(return_value=grab)
    if action == "unavailable":
        factory.side_effect = RuntimeError("key already in use")
    monkeypatch.setattr(d, "PreviewEnter", factory)
    d.GLib.timeout_add = Mock()
    a._maybe_complete_batch(s)
    a._maybe_complete_batch(s)
    assert "初稿" in a.banner.preview and "小玉" not in a.banner.preview
    assert ("回车" in a.banner.preview) == (action != "unavailable")
    factory.assert_called_once_with(11)
    a.x11.paste.assert_not_called()
    if action == "cancel":
        a._pending_stop_gen = 0
        a.recorder = Mock()
        a.cancel_recording()
        assert not a._poll_batch_preview(s)
        assert not s.batch.resolve(Result(job, "晚到稿", "ok"))
        a.x11.paste.assert_not_called()
        grab.close.assert_called_once()
        return
    if action == "choose":
        grab.poll.return_value = grab.down.return_value = True
        assert a._poll_batch_preview(s)
        a.x11.paste.assert_not_called()
        grab.down.return_value = False  # The model finished while Return was held.
    elif action == "focus":
        a.x11.focus.return_value = 77
    result = Result(job, "初稿", "timeout") if action == "timeout" else Result(job, "润色稿。", "ok")
    assert s.batch.resolve(result)
    a._maybe_complete_batch(s)
    assert not a._poll_batch_preview(s)
    spin_until(lambda: s.watch_stop.is_set())
    assert not a._poll_batch_preview(s)
    assert s.preview_grab is None and not s.pending_late_tickets
    if action == "focus":
        a.x11.paste.assert_not_called()
        a._write_clipboard.assert_called_once_with("润色稿。")
    else:
        a.x11.paste.assert_called_once_with(11)
        assert guard.prepare.call_args.args[0] == ("初稿" if action in ("choose", "timeout") else "润色稿。")
    assert a.x11.press_enter.call_count == int(action in ("wait", "unavailable"))
    a.x11.undo.assert_not_called()


def test_preview_choose_uses_even_the_first_local_batch_and_discards_late_results(monkeypatch):
    a = batch_app(monkeypatch, [], 80, delivery="preview")
    s = a.session
    s.segment_counter = 2
    first = "第一段原文" * 17 + "。"
    job, = s.batch.add(Piece(1, first, first))
    assert s.batch.resolve(Result(job, "已经润色第一段。", "ok"))
    s.batch.add(Piece(2, "第二段", "第二段"))
    last, = s.batch.seal()
    grab = Mock()
    grab.poll.return_value = grab.down.return_value = False
    monkeypatch.setattr(d, "PreviewEnter", Mock(return_value=grab))
    d.GLib.timeout_add = Mock()
    a._maybe_complete_batch(s)
    assert a.banner.preview.endswith(first + "第二段")
    grab.poll.return_value = True
    assert not a._poll_batch_preview(s)
    spin_until(lambda: s.watch_stop.is_set())
    assert not s.batch.resolve(Result(last, "迟到的第二段。", "ok"))
    a._maybe_complete_batch(s)
    a._fixture_paste.assert_called_once()
    assert a._fixture_paste.call_args.args[0] == first + "第二段"
    assert s.recognized == [first + "第二段"]
