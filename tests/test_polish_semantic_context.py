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
    assert "利用后面的语义消歧前面的错词" in prompt
    assert "子代理" in prompt and "把备件放在纸袋里" in prompt
    assert "必须保留" in prompt and "不确定就保留" in prompt
    assert "请两位同事检查代码。" in docs[-1]["content"]
    custom = p.build_polish_messages(
        "custom", "保持原话", "人工样例。", [], "Code", batch_review=True
    )
    assert "子代理" not in custom[0]["content"]
    assert "保持原话" in custom[0]["content"]


@pytest.mark.parametrize(
    "original,candidate,reason",
    [
        ("让纸袋里逐个检查代码。", "让子代理逐个检查代码。", ""),
        ("螺丝放在纸袋里。", "螺丝放在纸袋里。", ""),
        ("保留端口 1235。", "保留端口 1236。", "protected_tokens"),
        ("改用 7900 XTX。", "改用 7900 XT。", "protected_tokens"),
        ("操作 app.ts。", "操作 app.py。", "protected_tokens"),
        ("执行这个命令。", "执行这个命令;再执行。", "new_control_or_shell_char"),
        ("不要改前端，改后端。", "不要改后端，改前端。", "negation_scope"),
        ("千万不要提交。", "千万要提交。", "protected_tokens"),
        ("这里完整描述需求。", "", "empty_or_invalid"),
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
        ("让子代理检查代码，保留端口 1236。", "guarded", "protected_tokens"),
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
    assert orig not in out and candidate not in out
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
