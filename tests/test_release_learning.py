"""Standalone public learning and per-route context consent regressions."""
from datetime import datetime, timezone
import json
import time
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import dictation_learning as learning
import dictation_polish as polish

def test_local_candidate_keeps_human_in_control(tmp_path, monkeypatch):
    history=tmp_path/"history.jsonl"
    now=time.time()
    rows=[dict(ts=datetime.fromtimestamp(now-i-1,timezone.utc).isoformat(),
               raw="检查 WidgetFlow 工作流",final="检查 WidgetFlow 工作流",delivery="sent")
          for i in range(3)]
    history.write_text("\n".join(json.dumps(row,ensure_ascii=False) for row in rows))
    state=tmp_path/"learning"/"state.json"
    # The public ranker must never open an LLM endpoint.
    import http.client
    monkeypatch.setattr(http.client,"HTTPConnection",Mock(side_effect=AssertionError("network")))
    prefs=SimpleNamespace(get=lambda:{"hotwords":[],"correction_rules":[]})
    learner=learning.Learner(state,history,prefs,lambda:True)
    assert not learner.launch()
    assert learner.launch(manual=True)
    assert learner.guard.acquire(timeout=3)
    learner.guard.release()
    found=next(row for row in learner.store.snapshot()["pending"] if row["term"]=="WidgetFlow")
    assert learner.store.snapshot()["reviewed"]=={}
    learner.store.decide(learning.key(found),"allow")
    assert learner.store.snapshot()["reviewed"]
    assert prefs.get()["hotwords"]==[]

def test_unconfigured_context_never_probes_network():
    p=polish.LLMPolisher()
    p._opener=Mock(side_effect=AssertionError("no HTTP"))
    p._context_opener=Mock(side_effect=AssertionError("no HTTP"))
    for base in ("http://127.0.0.1:8080/v1","https://example.invalid/v1"):
        assert p._context_route(base,{},"")== (False,None)
        assert p._context_route(base,{"allow_session_context":False},"",review=True)==(False,None)
        assert p._context_route(base,{"allow_session_context":True},"",review=True)==(True,None)
    p._opener.open.assert_not_called()
    p._context_opener.open.assert_not_called()

def test_explicit_xdg_not_old_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME",str(tmp_path/"cfg"))
    monkeypatch.setenv("XDG_STATE_HOME",str(tmp_path/"state"))
    monkeypatch.delenv("DICTATION_PREFS",raising=False)
    repo=tmp_path/"old_project"
    repo.mkdir()
    old=repo/"dictation_prefs.json"
    old.write_text('{"example":"not imported"}')
    monkeypatch.setattr(polish,"ROOT_DIR",repo)
    assert polish.preferences_path()==tmp_path/"cfg/slash-is-all-you-need/preferences.json"
    assert polish.text_history_path()==tmp_path/"state/slash-is-all-you-need/logs/dictation_history.jsonl"
    assert old.read_text()=='{"example":"not imported"}'

def test_relative_xdg_ignored(tmp_path,monkeypatch):
    from slash_paths import config_dir,app_data_dir,state_dir
    monkeypatch.setenv("HOME",str(tmp_path))
    for key in ("XDG_CONFIG_HOME","XDG_DATA_HOME","XDG_STATE_HOME"):
        monkeypatch.setenv(key,"relative")
    assert config_dir()==tmp_path/".config/slash-is-all-you-need"
    assert app_data_dir()==tmp_path/".local/share/slash-is-all-you-need"
    assert state_dir()==tmp_path/".local/state/slash-is-all-you-need"
