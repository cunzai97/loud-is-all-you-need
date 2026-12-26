"""Model/privacy settings and VRAM gates. All endpoint/model data here are synthetic."""

import json
from pathlib import Path
from unittest.mock import Mock
import pytest

from dictation_model_config import local_asr_directory, build_route, endpoint_url


def model_dir(parent, variant):
    root = parent / variant
    root.mkdir()
    d, layers, h = (896, 18, 1024) if variant == "0.6B" else (1024, 24, 2048)
    cfg = {
        "model_type": "qwen3_asr",
        "architectures": ["Qwen3ASRForConditionalGeneration"],
        "audio_config": {"d_model": d, "encoder_layers": layers},
        "text_config": {"hidden_size": h},
    }
    (root / "config.json").write_text(json.dumps(cfg))
    for f in ("tokenizer.json", "tokenizer_config.json", "processor_config.json"):
        (root / f).write_text("{}")
    header = json.dumps(
        {"fake": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}
    ).encode()
    (root / "model.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + b"\0" * 4
    )
    return root


def test_supported_variant_and_complete_safetensor_headers(tmp_path):
    six = model_dir(tmp_path, "0.6B")
    large = model_dir(tmp_path, "1.7B")
    assert local_asr_directory(six, "0.6B", details=True)[1] == "0.6B"
    assert local_asr_directory(large, "1.7B") == str(large)
    with pytest.raises(ValueError):
        local_asr_directory(six, "1.7B")
    p = large / "model.safetensors"
    p.write_bytes(p.read_bytes()[:-1])
    with pytest.raises(ValueError):
        local_asr_directory(large, "1.7B")
    cfg = json.loads((six / "config.json").read_text())
    cfg["text_config"]["hidden_size"] = 99999
    (six / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        local_asr_directory(six)


def test_endpoint_masked_and_credentials_not_leaked_to_new_origin():
    root = {
        "api_key": "old synthetic secret",
        "api_key_env": "OLD_ENV",
        "base_url": "http://127.0.0.1:1235/v1",
    }
    current = {
        "name": "local",
        "extra_body": {"reasoning_effort": "low"},
        "api_key_file": "private.key",
    }
    args = dict(name="local", address=root["base_url"], model="test", enabled=True)
    same = build_route(current, root, **args)
    assert (
        same["extra_body"] == current["extra_body"]
        and same["api_key_file"] == "private.key"
    )
    args["address"] = "https://new.example/v1"
    with pytest.raises(ValueError):
        build_route(current, root, **args)
    changed = build_route(current, root, **args, consent=True)
    assert changed["allow_text_forwarding"] is True
    assert changed["api_key"] == changed["api_key_env"] == changed["api_key_file"] == ""
    assert changed["extra_body"] == current["extra_body"]
    new = build_route(
        {}, root, **args, new=True, consent=True, new_key="new synthetic key"
    )
    assert new["api_key"] == "new synthetic key" and new["api_key_env"] == ""
    for bad in [
        "http://external.example/v1",
        "https://user:secret@example.test/v1",
        "https://example.test/v1?k=secret",
        "ftp://host",
    ]:
        with pytest.raises(ValueError):
            endpoint_url(bad)


def test_new_privacy_and_legacy_config_migration_and_no_unauthorized_remote(tmp_path):
    from dictation_polish import PrefsStore, LLMPolisher, clear_text_history

    p = PrefsStore(tmp_path / "new.json")
    assert (
        p.get()["persist_text_history"] is False
        and p.get()["llm_polish"]["privacy_schema"] == 1
    )
    legacy = tmp_path / "old.json"
    legacy.write_text(
        json.dumps(
            {
                "llm_polish": {
                    "enabled": True,
                    "base_url": "https://old.example/v1",
                    "models": [],
                }
            }
        )
    )
    old = PrefsStore(legacy)
    assert old.get()["persist_text_history"] is True
    assert (
        LLMPolisher._model_entries(old.get()["llm_polish"])[0]["base_url"]
        == "https://old.example/v1"
    )
    cfg = p.get()["llm_polish"]
    cfg.update(base_url="https://other.example/v1", models=[])
    assert LLMPolisher._model_entries(cfg) == []
    cfg["models"] = [
        {
            "base_url": "https://other.example/v1",
            "enabled": True,
            "allow_text_forwarding": True,
        }
    ]
    assert len(LLMPolisher._model_entries(cfg)) == 1
    cfg["allow_text_forwarding"] = True
    cfg["models"] = [{"base_url": "https://different.example/v1", "enabled": True}]
    assert LLMPolisher._model_entries(cfg) == []
    history = tmp_path / "history"
    history.write_text("synthetic")
    link = tmp_path / "link"
    link.symlink_to(history)
    with pytest.raises(OSError):
        clear_text_history(link)
    assert history.read_text() == "synthetic"
    clear_text_history(history)
    assert history.read_text() == "" and history.stat().st_mode & 0o777 == 0o600


def test_forced_gpu_zero_or_postload_low_vram_reverts_cpu(monkeypatch):
    import dictation as a
    import dictation_devices as hw

    def run(free_values):
        client = a.ASRClient(Path("/tmp/mock-model"), 45670, "cuda")
        attempts = []
        loaded = []

        def start():
            attempts.append(client.device)
            client.process = Mock(pid=123)
            client.process.poll.return_value = None

        def info():
            return dict(
                pid=123,
                instance=client.instance,
                model=str(client.model_path),
                loaded=True,
                backend=client.device,
                gpu_id=client._gpu.id if client._gpu else "",
                gpu_pci=client._gpu.pci if client._gpu else "",
                gpu_selector_bound=bool(client._gpu),
            )

        def load(_):
            loaded.append(client.device)
            return info()

        free_iter = iter(free_values)
        monkeypatch.setattr(
            a,
            "discover_devices",
            lambda: [
                hw.GPU(
                    "cuda",
                    "GPU-a",
                    "0000:01:00.0",
                    "NVIDIA",
                    16000,
                    next(free_iter, 9000),
                    "GPU-a",
                    0,
                )
            ],
        )
        monkeypatch.setattr(
            a, "eligible", lambda pref, cfg, inv: hw.eligible(pref, cfg, inv, {})
        )
        monkeypatch.setattr(a, "available_ram_mib", lambda: 100000)
        monkeypatch.setattr(client, "_start_worker", start)
        monkeypatch.setattr(client, "health", info)
        monkeypatch.setattr(client, "_load", load)
        result = client.ensure_ready(new_session=True)
        assert result["backend"] == "cpu" and "CPU" in client.placement_note
        client.close()
        return attempts, loaded

    assert run([0]) == (["cpu"], ["cpu"])
    assert run([9000, 1000]) == (["cpu"], ["cpu"])
    assert run([9000, 9000, 1000]) == (["cuda", "cpu"], ["cpu"])
    assert run([9000, 9000, 9000, 1200]) == (["cuda", "cpu"], ["cuda", "cpu"])


def test_actual_settings_model_and_route_order_no_network(tmp_path, monkeypatch):
    import dictation as a
    from dictation_settings import SettingsDialog
    from dictation_endpoint_ui import EndpointDialog

    if not a.Gtk.init_check()[0]:
        pytest.skip("isolated GTK required")
    large = model_dir(tmp_path, "1.7B")
    small = model_dir(tmp_path, "0.6B")
    prefs = a.PrefsStore(tmp_path / "prefs.json")
    prefs.update_settings(
        {
            "llm_polish": {
                "wait_ms": 5000,
                "models": [
                    {
                        "name": "first",
                        "base_url": "http://127.0.0.1:1235/v1",
                        "model": "a",
                        "extra_body": {"foo": 1},
                    },
                    {
                        "name": "second",
                        "base_url": "http://127.0.0.1:1236/v1",
                        "model": "b",
                        "api_key": "synthetic private",
                    },
                ],
            }
        }
    )
    defaults = dict(
        silence_ms=1200,
        drain_ms=450,
        asr_idle_seconds=60,
        asr_device="auto",
        asr_model_path=str(large),
        asr_model_locked=False,
    )
    dialog = SettingsDialog(None, prefs, defaults)
    try:

        def route_run(editor):
            assert editor.key.get_text() == "" and not editor.key.get_visibility()
            editor.name.set_text("third")
            editor.address.set_text("https://synthetic.invalid/v1")
            editor.model.set_text("test")
            editor.consent.set_active(True)
            return a.Gtk.ResponseType.OK

        monkeypatch.setattr(EndpointDialog, "run", route_run)

        def run():
            assert dialog.model_variant.get_active_id() == "1.7B"
            dialog.model_path.set_text(str(small))
            dialog.model_variant.set_active_id("0.6B")
            dialog.endpoints._edit(True)
            dialog.endpoints.tree.get_selection().select_path(2)
            dialog.endpoints._move(-1)
            dialog.text_history.set_active(True)
            return a.Gtk.ResponseType.OK

        monkeypatch.setattr(dialog, "run", run)
        assert dialog.edit()
        p = prefs.get()
        assert (
            p["recording"]["asr_model_path"] == str(small)
            and p["recording"]["asr_model_variant"] == "0.6B"
        )
        assert p["persist_text_history"] is True and p["llm_polish"]["wait_ms"] == 5000
        assert [x["name"] for x in p["llm_polish"]["models"]] == [
            "first",
            "third",
            "second",
        ]
        assert p["llm_polish"]["models"][0]["extra_body"] == {"foo": 1}
        assert p["llm_polish"]["models"][2]["api_key"] == "synthetic private"
        assert p["llm_polish"]["models"][1]["allow_text_forwarding"] is True
    finally:
        dialog.destroy()
