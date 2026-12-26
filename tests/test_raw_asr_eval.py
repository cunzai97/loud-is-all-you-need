"""All tests synthetic; no microphone, worker or network calls."""
import importlib.util
import json
from pathlib import Path
import wave
import pytest

spec = importlib.util.spec_from_file_location("raw_asr_eval", Path(__file__).parents[1]/"scripts"/"eval_raw_asr.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixtures(tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path),"wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 1600)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([{
        "id":"x", "wav":"audio.wav", "reference":"使用 Testchip 和显存。",
        "expected":["Testchip","显存"],"forbidden":["TypeScript"],"tail":"显存",
        "domain_hotwords":["Testchip","显存"],"cuts_ms":[50],
    }],ensure_ascii=False))
    return manifest


def test_plan_has_no_network(tmp_path,monkeypatch):
    manifest=fixtures(tmp_path)
    monkeypatch.setattr(m,"ASRHTTP",lambda *_: pytest.fail("must not construct network client"))
    p=tmp_path/"plan.json"
    assert m.main([str(manifest),"--output",str(p)])==0
    plan=json.loads(p.read_text())
    assert plan["mode"]=="dry-run" and plan["planned_requests"]==9 and plan["network_requests"]==0
    assert p.stat().st_mode & 0o777 == 0o600


def test_simulated_evaluation(tmp_path):
    manifest=fixtures(tmp_path)
    outputs={v:["使用 Testchip","和显存。"] if v.startswith("segmented") else
             ["使用 Testchip 和显存。"] for v in m.VARIANTS}
    outputs["no_context"]=["使用 TypeScript 和使用前。"]
    mock=tmp_path/"mock.json"
    mock.write_text(json.dumps({"x":outputs},ensure_ascii=False))
    report=tmp_path/"report.json"
    assert m.main([str(manifest),"--mock-responses",str(mock),"--output",str(report)])==0
    data=json.loads(report.read_text())
    assert data["mode"]=="mock_simulated"
    assert data["summary"]["full_all_cases"]["no_context"]["forbidden_term_hit_rate"]==1
    assert data["summary"]["full_all_cases"]["no_context"]["tail_error_rate"]==1
    assert data["summary"]["full_all_cases"]["domain"]["mixed_token_error"]==0
    assert data["summary"]["paired_segmented_subset"]["segmented_current"]["cases"]==1
    assert data["summary"]["paired_segmented_subset"]["current"]["cases"]==1
    assert len({r["audio_sha256"] for r in data["results"]})==1
    for row in data["results"]:
        assert sum(s["audio_ms"] for s in row["segments"])==100
    fc=next(r for r in data["results"] if r["variant"]=="segmented_full_context")
    assert "使用 Testchip" in fc["segments"][1]["context"]


def test_metrics_and_endpoint():
    assert m.term_count("TypeScript Testchip Testchip2","Testchip")==1
    assert m.tokens("请用 TypeScript 检查") == ["请","用","typescript","检","查"]
    assert m.distance(["a","b"],["a","c"])==1
    assert m.endpoint_url("http://localhost:1234")=="http://127.0.0.1:1234/transcribe"
    for url in ["https://127.0.0.1:1234","http://example.com:1234","http://localhost:1234/foo",
                "http://user@127.0.0.1:1234","http://localhost:1234?q=a"]:
        with pytest.raises(ValueError):
            m.endpoint_url(url)


def test_prefs_allowlist(tmp_path):
    p=tmp_path/"prefs.json"
    p.write_text(json.dumps({"hotwords":["Testchip"],"llm_polish":{"api_key":"SECRET"}}))
    out=m.load_term_prefs(p)
    assert out["hotwords"]==["Testchip"] and "llm_polish" not in out

def test_worker_health_allowlist_and_protocol():
    from io import BytesIO
    from types import SimpleNamespace
    import numpy as np
    client = m.ASRHTTP("http://127.0.0.1:1234", 1)
    requests = []
    health = {"loaded": True, "model": "/private/path/model", "pid": 123,
              "instance": "test", "backend": "cpu", "device": "cpu", "precision": "fp32",
              "secret": "ignored"}
    def fake_open(req, timeout):
        requests.append(req)
        data = health if req.get_method()=="GET" else {"text":"raw"}
        return BytesIO(json.dumps(data).encode())
    client.opener = SimpleNamespace(open=fake_open)
    ident, public = client.health_identity()
    assert public["model"]=="model" and "secret" not in public and "pid" not in public
    assert client(b"\x00\x80\xff\x7f","显存","x","current",0)=="raw"
    assert requests[0].full_url.endswith("/health")
    assert requests[1].full_url.endswith("/transcribe")
    assert requests[1].get_header("X-asr-context")=="%E6%98%BE%E5%AD%98"
    assert np.frombuffer(requests[1].data,dtype="<f4").tolist()==[-1.0,32767/32768]
    health["pid"]=456
    assert client.health_identity()[0]!=ident
    health["loaded"]=False
    with pytest.raises(ValueError):
        client.health_identity()
