"""Only synthetic ranking responses; no live model, private history or requests."""
import json
import threading
from types import SimpleNamespace as NS

import pytest
import dictation_learning as d


def reply(content='{"ids":[1]}', finish="stop", reasoning=""):
    return {
        "choices": [{"finish_reason": finish,
                     "message": {"content": content, "reasoning_content": reasoning}}],
        "usage": {"completion_tokens": 180},
    }


def test_complete_json_only():
    assert d._rank_ids(reply(), 3, 512) == [1]
    assert d._rank_ids(reply('{"ids":[]}'), 3, 512) == []
    assert d._rank_ids(reply('{"ids":[2,0,1]}'), 3, 512) == [2, 0, 1]


@pytest.mark.parametrize("result,code", [
    (reply("", "length", "synthetic hidden reasoning"), "token_limit"),
    (reply('{"ids":[1', "length"), "token_limit"),
    (reply('{"ids":[1]}', "length"), "token_limit"),
    (reply('{"ids":[1]}', None), "incomplete"),
    (reply('{"ids":[1]}', "tool_calls"), "incomplete"),
    (reply(None, "stop", "ignored"), "empty_content"),
    (reply('{"ids":[1', "stop"), "invalid_json"),
    (reply('{"ids":[0],"ids":[1]}'), "invalid_json"),
    (reply('{"ids":[1],"other":"synthetic"}'), "schema_mismatch"),
    (reply('{"ids":[true]}'), "invalid_ids"),
    (reply('{"ids":[3]}'), "invalid_ids"),
    (reply('{"ids":[1,1]}'), "invalid_ids"),
    (reply('{"ids":[-1]}'), "invalid_ids"),
    (reply('{"ids":[1.0]}'), "invalid_ids"),
    (reply(json.dumps({"ids": list(range(13))})), "invalid_ids"),
    (reply('x' * 2049), "content_too_large"),
    ({"choices": []}, "response_structure"),
])
def test_reason_specific_fail_closed_and_no_content_logged(result, code, capsys):
    # Enough room for the max-items test, but reject 3 separately below.
    count = 13 if code == "invalid_ids" and result == reply(json.dumps({"ids": list(range(13))})) else 3
    with pytest.raises(d.Later):
        d._rank_ids(result, count, 512)
    text = capsys.readouterr().out
    assert f"code={code}" in text
    assert "content_chars=" in text and "max_tokens=512" in text
    assert "synthetic hidden reasoning" not in text
    assert '"ids"' not in text and "ignored" not in text


def stub_ranker(monkeypatch, response, *, profile="muse-glimmer-xtx-q4km-vulkan-dynamic",
                cancel=False):
    ranker = d.LocalRanker()
    calls = []

    def http(port, path, stop, body=None):
        calls.append((port, path, body))
        if path == "/api/health":
            return {"service": "web-llama", "runtimes": {"1235": {
                "phase": "READY", "pid": 42, "profile_id": profile,
                "endpoint_port": 1235, "upstream_url": "http://127.0.0.1:1240",
                "active_requests": 0, "pending_requests": 0, "upstream_sleeping": False,
            }}}
        if path.startswith("/slots"):
            return [{"is_processing": False}]
        if path == "/v1/models":
            return {"data": [{"id": profile}]}
        if cancel:
            stop.set()
        return response

    monkeypatch.setattr(ranker, "http", http)
    return ranker, calls


def synthetic_rows(n):
    return [dict(term=f"SyntheticTerm{i}", raw=3, edited_only=1, days=2,
                 group="general", last_day="2099-01-01") for i in range(n)]


def test_bounded_compact_schema_and_resident_muse_low(monkeypatch):
    rows = synthetic_rows(64)
    ranker, calls = stub_ranker(monkeypatch, reply('{"ids":[63,1]}'))
    assert ranker(rows, threading.Event()) == [rows[63], rows[1]]
    assert [call[:2] for call in calls] == [
        (1235, "/api/health"), (1240, "/slots?fail_on_no_slot=1"),
        (1240, "/v1/models"), (1240, "/v1/chat/completions")]
    payload = calls[-1][2]
    assert payload["max_tokens"] == 1024
    assert payload["chat_template_kwargs"] == {"enable_thinking": False,
                                              "reasoning_effort": "low"}
    data = payload["messages"][1]["content"]
    old_json = json.dumps([{"id": i, "词": r["term"], "原文条数": r["raw"],
                           "仅整理稿条数": r["edited_only"], "天数": r["days"],
                           "领域": d.GROUPS[r["group"]]} for i, r in enumerate(rows)],
                          ensure_ascii=False)
    assert len(data.encode()) < len(old_json.encode()) * 0.6
    assert len(json.loads(data)) == 64
    assert json.loads(data)[63] == [63, "SyntheticTerm63", 3, 1, 2, "通用"]
    assert "2099-01-01" not in data
    ids = payload["response_format"]["json_schema"]["schema"]["properties"]["ids"]
    assert ids == {"type": "array", "maxItems": 12,
                   "items": {"type": "integer", "minimum": 0, "maximum": 63}}


def test_cancellation_never_adopts(monkeypatch):
    ranker, calls = stub_ranker(monkeypatch, reply('{"ids":[0]}'), cancel=True)
    with pytest.raises(d.Later, match="让位"):
        ranker(synthetic_rows(2), threading.Event())
    assert len(calls) == 4


def test_oversize_or_empty_never_contacts_model(monkeypatch):
    ranker, calls = stub_ranker(monkeypatch, reply())
    assert ranker([], threading.Event()) == []
    with pytest.raises(d.Later, match="上限"):
        ranker(synthetic_rows(65), threading.Event())
    assert calls == []


def test_http_post_timeout_budget_and_non_json_response(monkeypatch, capsys):
    observed = []

    class Connection:
        def __init__(self, host, port, timeout):
            observed.append((host, port, timeout))
            self.sock = None
        def connect(self):
            pass
        def request(self, *_args, **_kwargs):
            pass
        def getresponse(self):
            return NS(status=200, read=lambda _max: b"private content must not be logged")
        def close(self):
            pass

    monkeypatch.setattr(d.http.client, "HTTPConnection", Connection)
    with pytest.raises(d.Later, match="JSON"):
        d.LocalRanker().http(1240, "/v1/chat/completions", threading.Event(),
                            {"max_tokens": 1024})
    assert observed == [("127.0.0.1", 1240, 38)]
    assert "private content" not in capsys.readouterr().out
