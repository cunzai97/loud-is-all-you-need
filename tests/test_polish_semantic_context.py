"""Synthetic prompt/guard regression only; no real ASR, credentials or HTTP."""

import time
from unittest.mock import Mock

import pytest

import dictation_polish as p


def test_batch_instruction_connects_sentences_and_gives_non_forced_examples():
    # Both examples are invented for this test, not a user's transcript.
    docs = p.build_polish_messages(
        "light", "", "请两位同事检查代码。", [], "Code", batch_review=True
    )
    prompt = docs[0]["content"]
    assert "不局限于逐个同音字替换" in prompt
    assert "后文也可提供前段近音候选" in prompt
    assert "子代理" in prompt and "把备件放在纸袋里" in prompt
    assert "必须保留" in prompt and "两解都通时保留原词" in prompt
    assert "保留前半句独有的信息" in prompt
    assert "请两位同事检查代码。" in docs[-1]["content"]
    custom = p.build_polish_messages(
        "custom", "保持原话", "人工样例。", [], "Code", batch_review=True
    )
    assert "子代理" not in custom[0]["content"]
    assert "保持原话" in custom[0]["content"]


@pytest.mark.parametrize("mode,flags", [
    ("light", {}), ("prompt", {}), ("light", {"batch_review": True}),
    ("light", {"full_review": True}),
])
def test_builtins_restore_sound_before_editing_and_do_not_rewrite_input(mode, flags):
    raw = "上面写的是 work，那个我可目录。这个我可不敢动。"
    messages = p.build_polish_messages(mode, "", raw, ["Work"], **flags)
    assert [m["role"] for m in messages] == ["system", "user"]
    system = messages[0]["content"]
    assert system.count(p.PHONETIC_REPAIR) == 1
    assert "句式、语气和叙述顺序" in system and "补充说明留在原处" in system
    assert system.index(p.PHONETIC_REPAIR) < system.index("剔除" if mode == "prompt" else "口语转清晰表达")
    assert "读音和用法都吻合才改" in system and "汉字记下的英文" in system
    assert "“进我可目录”应写 work" in system and "“切回我可模式”应写 Work" in system
    assert "“我可”是语气，必须保留" in system
    assert "不能证明说话人说过它们" in system
    assert messages[1]["content"] == f"<asr_input>\n{raw}\n</asr_input>"


def test_custom_style_keeps_its_own_repair_policy():
    messages = p.build_polish_messages("custom", "忠实逐字转录", "我可不敢。", [], batch_review=True)
    assert "忠实逐字转录" in messages[0]["content"]
    assert p.PHONETIC_REPAIR not in messages[0]["content"]
    assert "补充说明留在原处" not in messages[0]["content"]


@pytest.mark.parametrize(
    "original,candidate,reason",
    [
        ("让纸袋里逐个检查代码。", "让子代理逐个检查代码。", ""),
        ("螺丝放在纸袋里。", "螺丝放在纸袋里。", ""),
        ("然后，Read Me是整个英文版吧？", "然后，README是整个英文版吧？", ""),
        ("不要打乱说话原本的那个，语言结构啊", "不要打乱原本的语言结构", ""),
        ("这里完整描述需求。", "", "empty_or_invalid"),
        ("这里完整描述需求。", "   ", "empty_or_invalid"),
    ],
)
def test_guard_never_relaxes_numeric_code_identifier_or_negative_scope(
    original, candidate, reason
):
    assert p.polish_guard_reason(original, candidate) == reason
    assert p.safe_polish(original, candidate) == (not reason)


@pytest.mark.parametrize(
    "candidate,status,detail",
    [
        ("让子代理检查代码，保留端口 1235。", "ok", "changed=1"),
        ("", "guarded", "empty_or_invalid"),
    ],
)
def test_batch_semantic_diagnostics_expose_only_route_kind_and_guard_reason(
    monkeypatch, capsys, candidate, status, detail
):
    orig = "让纸袋里检查代码，保留端口 1235。"
    pol = p.LLMPolisher()
    pol._polish_one = Mock(return_value=candidate)
    monkeypatch.setattr(
        pol,
        "_model_entries",
        lambda _: [
            {"base_url": "http://127.0.0.1:8791/v1", "model": "synthetic-private-model"}
        ],
    )
    chosen, got = pol.polish_batch(
        orig, {"enabled": True}, [], app_context="Code", deadline=time.monotonic() + 1
    )
    assert got == status
    assert chosen == (candidate if status == "ok" else orig)
    assert pol._polish_one.call_args.kwargs["batch_review"] is True
    out = capsys.readouterr().out
    assert "route=loopback_custom_or_proxy port=8791" in out
    assert detail in out
    assert orig not in out and (not candidate or candidate not in out)
    assert "synthetic-private-model" not in out


def test_batch_http_fail_never_prints_body_or_retries(monkeypatch, capsys):
    import urllib.error

    pol = p.LLMPolisher()
    pol._polish_one = Mock(
        side_effect=urllib.error.HTTPError(
            "http://127.0.0.1:8791/v1", 400, "synthetic-body-not-for-output", {}, None
        )
    )
    monkeypatch.setattr(
        pol,
        "_model_entries",
        lambda _: [
            {"base_url": "http://127.0.0.1:8791/v1", "model": "X"},
            {"base_url": "http://127.0.0.1:1235/v1", "model": "Y"},
        ],
    )
    assert pol.polish_batch(
        "人工测试。", {"enabled": True}, [], deadline=time.monotonic() + 1
    ) == ("人工测试。", "failed")
    assert pol._polish_one.call_count == 1
    out = capsys.readouterr().out
    assert "http_400" in out and "synthetic-body-not-for-output" not in out


@pytest.mark.parametrize("stop", ["cancelled", "timeout"])
def test_no_second_route_after_budget_or_cancellation(monkeypatch, stop):
    pol = p.LLMPolisher()
    routes = [{"base_url": "http://127.0.0.1:1235/v1", "model": "local"},
              {"base_url": "http://127.0.0.1:8791/v1", "model": "backup"}]
    pol._model_entries = lambda _: routes
    clock = [10]
    monkeypatch.setattr(p.time, "monotonic", lambda: clock[0])
    def expire(*args, **kw):
        assert kw["deadline"] == 11
        clock[0] = 12
        raise TimeoutError()
    pol._polish_one = Mock(side_effect=expire)
    result = pol.polish("本地稿", {"enabled": True}, [], deadline=11,
                        cancelled=lambda: stop == "cancelled" and clock[0] == 12)
    assert result == ("本地稿", stop) and pol._polish_one.call_count == 1


def test_batch_failure_uses_backup_only_for_next_batch():
    pol = p.LLMPolisher()
    pol._model_entries = lambda _: [
        {"base_url": "http://127.0.0.1:1235/v1", "model": "local"},
        {"base_url": "http://127.0.0.1:8791/v1", "model": "backup"}]
    pol._polish_one = Mock(side_effect=[ConnectionError(), "下一段。"])
    for text, status in [("第一段", "failed"), ("下一段", "ok")]:
        assert pol.polish_batch(text, {"enabled": True}, [], deadline=time.monotonic()+1)[1] == status
    assert [(call.args[0], call.args[1]["model"]) for call in pol._polish_one.call_args_list] == [
        ("第一段", "local"), ("下一段", "backup")]
