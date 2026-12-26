"""Offline: a changing Web-Llama catalog and model-scoped dictation kwargs."""
import io
import json
from unittest.mock import Mock

from dictation_polish import LLMPolisher

BASE = "http://127.0.0.1:1235/v1"
MUSE = "muse-glimmer-xtx-q4km-vulkan-dynamic"


def entry(base=BASE, model=""):
    return {"base_url": base, "model": model}


def catalog(*pairs):
    return io.BytesIO(json.dumps({"data": [
        {"id": name, "web_llama_prepared": port is not None, "web_llama_port": port}
        for name, port in pairs]}).encode())


def test_resolver_tracks_prepared_port_not_first_visible_no_stale_cache():
    llm = LLMPolisher()
    llm._opener = Mock()
    llm._opener.open.side_effect = [
        catalog(("other", None), ("v100", 1236), (MUSE, 1235)),
        catalog(("other", 1235), ("v100", 1236), (MUSE, None))]
    assert llm._resolve_model(BASE, entry(), "") == MUSE
    assert llm._resolve_model(BASE, entry(), "") == "other"
    assert llm._opener.open.call_count == 2


def test_second_port_explicit_and_standard_catalog_remain_separate():
    base = BASE.replace("1235", "1236")
    llm = LLMPolisher()
    llm._opener = Mock()
    assert llm._resolve_model(base, entry(base, "pinned"), "") == "pinned"
    llm._opener.open.assert_not_called()
    llm._opener.open.side_effect = [
        catalog(("other", 1235), ("v100", 1236)),
        io.BytesIO(b'{"data":[{"id":"standard"}]}')]
    assert llm._resolve_model(base, entry(base), "") == "v100"
    generic = "http://127.0.0.1:8100/v1"
    assert llm._resolve_model(generic, entry(generic), "") == "standard"
    assert llm._resolve_model(generic, entry(generic), "") == "standard"
    assert llm._opener.open.call_count == 2


def test_low_only_for_measured_local_auto_card_and_user_override_wins():
    def make(name, e):
        return LLMPolisher._base_payload(name, [], e)

    assert make(MUSE, entry())["chat_template_kwargs"] == {
        "enable_thinking": False, "reasoning_effort": "low"}
    for model, e in [(MUSE, entry("https://example.invalid/v1")), ("other", entry()),
                     (MUSE, entry(model="explicit"))]:
        assert make(model, e)["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in make(MUSE, {**entry(), "chat_template_kwargs": False})
    assert make(MUSE, {**entry(), "extra_body": {"chat_template_kwargs": {"x": 1}}})[
        "chat_template_kwargs"] == {"x": 1}
