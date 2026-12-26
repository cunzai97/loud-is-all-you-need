"""Character batching and real application's ASR/worker/stop entry points.

Only synthetic text/PCM and fake delivery. No user files, microphone, model,
GPU or real clipboard. Independent X11/browser tests verify delivery separately.
"""
from dataclasses import replace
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


def test_paste_first_watches_for_edits_only_after_stop(monkeypatch):
    a = batch_app(monkeypatch, [], delivery="paste")
    a.session.batch_cfg["batch_delivery"] = "paste"
    a.session_active = False
    a._asr_warming = True
    a._pending_stop_gen = 0
    a._start_input_watch = Mock()
    a.recorder = Mock()
    a._play_sound = Mock()
    a._complete_stop_after_drain = Mock()
    a.start_recording()
    assert a.session_active and a.session.batch_delivery == "paste"
    a._start_input_watch.assert_not_called()
    a.stop_recording(0)
    a._start_input_watch.assert_called_once_with(a.session)


@pytest.mark.parametrize("delivery", ["copy", "paste", "session"])
def test_actual_gtk_batch_settings_roundtrip_is_opt_in(tmp_path, monkeypatch, delivery):
    from dictation_settings import SettingsDialog
    if not d.Gtk.init_check()[0]:
        pytest.skip("isolated GTK display required")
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
            return d.Gtk.ResponseType.OK
        monkeypatch.setattr(dialog,"run",run)
        assert dialog.edit()
        cfg=prefs.get()["llm_polish"]
        assert cfg["batch_chars"]==160 and cfg["batch_delivery"]==delivery
        assert cfg["segment_mode"]=="batch" and cfg["wait_ms"]==5000
        assert cfg["prewarm_on_record"] is True and cfg["final_review"] is False
    finally:dialog.destroy()
