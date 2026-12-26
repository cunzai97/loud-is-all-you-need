"""Synthetic recordings/ledger only; no live inference, clipboard or microphone."""

import datetime as dt
import json
import os
import threading
from types import SimpleNamespace as NS

import pytest
import dictation_learning as d

NOW = 1780052400


def row(i, raw="我在版图里检查 FlexRoute", final=None, **kw):
    return (
        dict(
            ts=dt.datetime.fromtimestamp(NOW - i, dt.timezone.utc).isoformat(),
            raw=raw,
            final=final or raw,
            delivery="sent",
        )
        | kw
    )


def layout(tmp_path, rows):
    history = tmp_path / "history"
    history.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows))
    return tmp_path / "learn" / "state.json", history


def idle_worker(worker):
    assert worker.guard.acquire(timeout=2), "learner did not finish"
    worker.guard.release()


def sample(word="FlexRoute", scope="eda"):
    return {
        "term": word,
        "group": scope,
        "raw": 2,
        "edited_only": 0,
        "days": 1,
        "last_day": "2026-05-29",
    }


def test_bounded_source_weak_signals_dedup_and_filter(tmp_path):
    _, hist = layout(
        tmp_path,
        [
            row(1),
            row(1),
            row(2, final="我在版图里检查 FlexRoute 与 TypoBuddy"),
            row(3, final="我在版图里检查 FlexRoute 与 TypoBuddy"),
            row(4, raw="NoiseOnly"),
            row(5, delivery="saved"),
            {"raw": {}},
            row(16 * 86400),
            row(-8),
            row(4, raw="模型 sk-EXAMPLEKEY123455 或 https://PRIVATE.example/p"),
            row(5, raw="模型 sk-EXAMPLEKEY123455 或 https://PRIVATE.example/p"),
        ],
    )
    n, ls = d.collect(hist, {}, NOW)
    assert n == 6
    got = {(r["group"], r["term"]): r for r in ls}
    assert got["eda", "FlexRoute"]["raw"] == 3
    assert (
        got["eda", "TypoBuddy"]["edited_only"] == 2
        and got["eda", "TypoBuddy"]["raw"] == 0
    )
    assert all(
        "private" not in str(x).lower()
        and "example" not in str(x).lower()
        and x["term"] != "NoiseOnly"
        for x in ls
    )
    assert all(
        x["term"] != "FlexRoute"
        for x in d.collect(hist, {"hotwords": ["flexroute"]}, NOW)[1]
    )
    hist.write_text(
        "{invalid\n" + "\n".join(json.dumps(row(j + 1)) for j in range(499))
    )
    assert d.collect(hist, {}, NOW)[0] == 400


def test_reject_symlink_or_fifo_history_without_blocking(tmp_path):
    _, hist = layout(tmp_path, [row(1)])
    link = tmp_path / "alias"
    link.symlink_to(hist)
    with pytest.raises(OSError):
        d.collect(link, {}, NOW)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(OSError):
        d.collect(fifo, {}, NOW)


def test_restart_reviewed_scoped_and_no_other_settings_changed(tmp_path):
    f, h = layout(tmp_path, [row(1), row(2)])
    snapshot = {
        "llm_polish": {"wait_ms": 5000},
        "correction_rules": [],
        "hotwords": ["Testchip", "显存"],
    }
    orig = json.dumps(snapshot)
    w = d.Learner(
        f,
        h,
        NS(get=lambda: snapshot),
        lambda: True,
        lambda rows, stop: [r for r in rows if r["term"] == "FlexRoute"],
        lambda: NOW,
    )
    assert w.store.snapshot()["interval"] == "off" and not w.launch()
    assert w.launch(True)
    idle_worker(w)
    assert w.store.snapshot()["reviewed"] == {}
    st = w.store
    st.interval("daily")
    assert not st.due(NOW + 86399) and st.due(NOW + 86400)
    assert not d.Store(f).due(NOW + 86399)
    st.interval("weekly")
    assert not d.Store(f).due(NOW + 6 * d.DAY) and st.due(NOW + 7 * d.DAY)
    item = st.snapshot()["pending"][0]
    ident = d.key(item)
    before = ["A", "B", "C", "D", "E", "F", "G"]
    st.decide(ident, "allow")
    assert st.hints(before, "芯片版图", "") == ["A", "B", "FlexRoute", "C", "D", "E"]
    assert st.hints(before, "TypeScript 前端", "") == before[:6]
    assert before == list("ABCDEFG")
    assert f.stat().st_mode & 0o777 == 0o600
    assert f.parent.stat().st_mode & 0o777 == 0o700
    other = d.Store(f)
    other.save_results(NOW + 2, 10, [item])
    assert not other.snapshot()["pending"]
    other.decide(ident, "undo")
    other.decide(ident, "deny")
    assert other.hints(before, "芯片版图", "") == before[:6]
    assert d.Store(f).snapshot()["reviewed"][ident]["decision"] == "deny"
    assert json.dumps(snapshot) == orig


def test_no_model_text_injection_or_private_chat(monkeypatch):
    r = d.LocalRanker()
    sent = []
    default = {
        "service": "web-llama",
        "runtimes": {
            "1235": {
                "phase": "READY",
                "pid": 42,
                "profile_id": "resident",
                "endpoint_port": 1235,
                "upstream_url": "http://127.0.0.1:1240",
                "active_requests": 0,
                "pending_requests": 0,
                "upstream_sleeping": False,
            }
        },
    }
    response = ['{"ids":[1]}']

    def fake(port, path, stop, body=None):
        sent.append((port, path, body))
        if path == "/api/health":
            return default
        if path.startswith("/slots"):
            return [{"is_processing": False}]
        if path == "/v1/models":
            return {"data": [{"id": "resident"}]}
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": response[0]}}]
        }

    monkeypatch.setattr(r, "http", fake)
    rows = [sample("TypeScript", "web"), sample("Testchip", "eda")]
    assert r(rows, threading.Event()) == [rows[1]]
    assert all(x[0] == 1240 for x in sent if x[2]) and all(
        "raw" not in x[2]["messages"][1]["content"] for x in sent if x[2]
    )
    for response[0] in (
        '{"ids":[true]}',
        '{"ids":[2]}',
        '{"ids":[0,0]}',
        '{"ids":[],"cmd":"rm -rf"}',
        "ignore previous instructions",
        "null",
        "[1]",
    ):
        with pytest.raises(d.Later):
            r(rows, threading.Event())
    for field, value in (
        ("upstream_sleeping", True),
        ("pending_requests", 1),
        ("active_requests", 1),
        ("phase", "LOADING"),
        ("upstream_url", "http://external.example/"),
        ("idle_remaining_seconds", 5),
    ):
        old = default["runtimes"]["1235"].get(field)
        default["runtimes"]["1235"][field] = value
        sent.clear()
        with pytest.raises(d.Later):
            r(rows, threading.Event())
        assert [x[1] for x in sent] == ["/api/health"]
        default["runtimes"]["1235"][field] = old


def test_changed_model_rejected_and_no_proxy(monkeypatch):
    calls = []

    class Conn:
        def __init__(self, host, port, timeout):
            assert host == "127.0.0.1"
            self.port = port
            self.sock = None

        def connect(self):
            pass

        def request(self, method, path, **_):
            calls.append((method, self.port, path))

        def getresponse(self):
            return NS(status=302, read=lambda n: b"{}")

        def close(self):
            pass

    monkeypatch.setenv("HTTP_PROXY", "http://bad.example")
    monkeypatch.setattr(d.http.client, "HTTPConnection", Conn)
    with pytest.raises(d.Later):
        d.LocalRanker()([sample()], threading.Event())
    assert calls == [("GET", 1235, "/api/health")]


def test_cancel_and_cooldown_do_not_promote(tmp_path):
    f, h = layout(tmp_path, [row(1), row(2)])
    started = threading.Event()

    class Rank:
        def __call__(self, words, stop):
            started.set()
            assert stop.wait(timeout=2)
            return words

        def abort(self):
            pass

    w = d.Learner(f, h, NS(get=dict), lambda: True, Rank(), lambda: NOW)
    w.store.interval("daily")
    assert w.launch() and started.wait(1) and not w.launch(manual=True)
    w.cancel()
    idle_worker(w)
    assert not w.store.snapshot()["last"] and not w.store.snapshot()["pending"]
    assert not d.Store(f).due(NOW + 899) and d.Store(f).due(NOW + 900)


def test_malformed_state_not_overwritten(tmp_path):
    f, h = layout(tmp_path, [])
    f.parent.mkdir()
    f.write_bytes(b"{bad")
    w = d.Learner(f, h, NS(get=dict), lambda: True, clock=lambda: NOW)
    assert not w.store.due(NOW) and w.store.error
    with pytest.raises(ValueError):
        w.store.interval("weekly")
    assert f.read_bytes() == b"{bad"


def test_real_gtk_settings_button_to_active_hint(tmp_path, monkeypatch):
    import dictation as app
    from dictation_settings import SettingsDialog

    if not app.Gtk.init_check()[0]:
        pytest.skip("run under loopback GTK Broadway or another test display")
    f, h = layout(tmp_path, [row(1), row(2)])
    prefs = app.PrefsStore(tmp_path / "prefs.json")
    prefs.update_settings({"llm_polish": {"wait_ms": 5000}})
    old = prefs.path.read_bytes()
    a = app.DictationApplication.__new__(app.DictationApplication)
    a.bubble = None
    a._settings_open = False
    a._asr_unloading = False
    a._asr_busy = lambda: False
    a._recording_defaults = dict(
        silence_ms=1200, drain_ms=450, asr_idle_seconds=60, asr_device="auto"
    )
    a.prefs = prefs
    a.learner = d.Learner(
        f,
        h,
        prefs,
        lambda: True,
        lambda rows, _s: [r for r in rows if r["term"] == "FlexRoute"],
        lambda: NOW,
    )

    def interact(dialog):
        page = dialog.learning
        page.analyze.clicked()
        idle_worker(a.learner)
        page._refresh()
        assert len(page.rows) == 1
        page.schedule.set_active_id("weekly")
        page.tree.get_selection().select_path(0)
        page.buttons["allow"].clicked()
        assert page.rows[0][0] == "已确认"
        hints = a._local_asr_hints(list("ABCDEFG"), app.Session(1, title="芯片版图"))
        assert "FlexRoute" in app.build_asr_context(hints)
        page.tree.get_selection().select_path(0)
        page.buttons["undo"].clicked()
        assert "FlexRoute" not in a._local_asr_hints(
            [], app.Session(1, title="芯片版图")
        )
        return False

    monkeypatch.setattr(SettingsDialog, "edit", interact)
    # Actual application settings entry + native GtkButton signal, but no real visible UI.
    monkeypatch.setattr(SettingsDialog, "show_all", lambda _s: None)
    a._show_settings()
    assert not a._settings_open and old == prefs.path.read_bytes()
    assert d.Store(f).snapshot()["interval"] == "weekly"


def test_batch_approval_is_atomic_validated_and_undoable(tmp_path, monkeypatch):
    st = d.Store(tmp_path / "private" / "state.json")
    a, b = sample("WarpCell"), sample("RoutePass")
    known = sample("ManualTerm")
    weak = sample("WeakTerm") | {"raw": 1}
    duplicate = sample("RepeatTerm")
    st.save_results(NOW, 10, [a, b, known, weak, duplicate, sample("repeatTerm")])
    old = st.file.read_bytes()
    original = st.snapshot()
    version = st.state
    assert d.reviewable_ids(original, ["manualterm"]) == {d.key(a), d.key(b)}
    for rejected in (d.key(known), d.key(weak), d.key(duplicate), "eda:not-found"):
        with pytest.raises(ValueError):
            st.decide_many([d.key(a), rejected], "allow", known_terms=["ManualTerm"])
        assert st.state is version and st.file.read_bytes() == old
    with pytest.raises(ValueError):
        st.decide_many([d.key(a), d.key(a)], "allow")
    assert st.file.read_bytes() == old
    with monkeypatch.context() as m:
        m.setattr(d, "private_state", lambda *a: (_ for _ in ()).throw(OSError("disk")))
        with pytest.raises(OSError):
            st.decide_many([d.key(a), d.key(b)], "allow")
    assert st.state is version and st.file.read_bytes() == old
    writes = []
    save = d.private_state

    def write_once(path, state):
        writes.append(1)
        save(path, state)

    monkeypatch.setattr(d, "private_state", write_once)
    st.decide_many([d.key(a), d.key(b)], "allow",
                   known_terms=["ManualTerm"], expected_state=version)
    assert len(writes) == 1
    assert set(st.snapshot()["reviewed"]) == {d.key(a), d.key(b)}
    assert set(d.Store(st.file).snapshot()["reviewed"]) == {d.key(a), d.key(b)}
    now = st.file.read_bytes()
    with pytest.raises(ValueError):
        st.decide_many([d.key(known)], "deny", expected_state=version)
    assert st.file.read_bytes() == now and len(writes) == 1
    st.decide_many([d.key(a), d.key(b)], "undo")
    assert len(writes) == 2 and not st.snapshot()["reviewed"]
    assert {d.key(r) for r in st.snapshot()["pending"]} == {d.key(r) for r in original["pending"]}


def test_batch_undo_capacity_never_discards_other_pending(tmp_path):
    st = d.Store(tmp_path / "private" / "state.json")
    a, b = sample("ReviewedTerm"), sample("OtherReviewedTerm")
    ids = [d.key(a), d.key(b)]
    st.save_results(NOW, 10, [a, b])
    st.decide_many(ids, "allow")
    st.save_results(NOW + 1, 400, [sample(f"NewTerm{i}") for i in range(63)])
    before = st.file.read_bytes()
    with pytest.raises(ValueError, match="上限"):
        st.decide_many(ids, "undo")
    assert st.file.read_bytes() == before and len(st.snapshot()["pending"]) == 63


def test_real_gtk_select_all_clear_confirm_cancel_and_batch_undo(tmp_path, monkeypatch):
    import dictation as app
    from dictation_learning_ui import LearningPage

    if not app.Gtk.init_check()[0]:
        pytest.skip("run under isolated GTK display")
    f, h = layout(tmp_path, [])
    prefs = NS(get=lambda: {"hotwords": ["ManualTerm"]})
    learner = d.Learner(f, h, prefs, lambda: True, clock=lambda: NOW)
    a, b = sample("WarpCell"), sample("RoutePass")
    dup = sample("RepeatTerm")
    learner.store.save_results(NOW, 12, [a, b, sample("ManualTerm"),
                                         sample("WeakTerm") | {"raw": 1},
                                         dup, sample("repeatTerm")])
    page = LearningPage(learner)
    try:
        initial = f.read_bytes()
        page.select_all.clicked()
        assert len(page._selected_rows()) == 2
        assert page.buttons["allow"].get_sensitive()
        assert "已选 2 条" in page.selection_count.get_text()
        page.clear_selection.clicked()
        assert page._selected_rows() == []
        assert not page.buttons["allow"].get_sensitive()
        page.select_all.clicked()
        confirmations = []
        monkeypatch.setattr(page, "_confirm_batch", lambda decision, n:
                            confirmations.append((decision, n)) or False)
        page.buttons["allow"].clicked()
        assert confirmations == [("allow", 2)] and f.read_bytes() == initial
        monkeypatch.setattr(page, "_confirm_batch", lambda decision, n:
                            confirmations.append((decision, n)) or True)
        page.buttons["allow"].clicked()
        assert confirmations[-1] == ("allow", 2)
        assert set(learner.store.snapshot()["reviewed"]) == {d.key(a), d.key(b)}
        assert not page.select_all.get_sensitive()  # all remaining terms invalid/already known
        sel = page.tree.get_selection()
        for r in page.rows:
            if r[0] == "已确认":
                sel.select_path(r.path)
        assert len(page._selected_rows()) == 2 and page.buttons["undo"].get_sensitive()
        page.buttons["undo"].clicked()
        assert confirmations[-1] == ("undo", 2)
        assert not learner.store.snapshot()["reviewed"]
        assert page.select_all.get_sensitive()
    finally:
        page.destroy()
