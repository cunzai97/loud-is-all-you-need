from __future__ import annotations

from typing import Any

import httpx

from pipecat.adapters.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.services.openai.llm import OpenAILLMService

# 与旧 app/llm.py 一致的采样参数。
_TEMPERATURE = 0.65
_TOP_P = 0.9
_MAX_TOKENS = 512

# 本地 Qwen / vLLM / llama.cpp 端点需要的额外请求参数（关闭思考模式）。
# 云端 OpenAI 会 400，可在 settings.json 的 llm.extra_body 里覆盖或置空。
_QWEN_EXTRA_BODY = {
    "chat_template_kwargs": {"enable_thinking": False},
    "reasoning_budget_tokens": 0,
}


class LocalOpenAILLMService(OpenAILLMService):
    """本地 OpenAI 兼容端点的补充参数通过 SDK 的 extra_body 下发。

    基类把 settings.extra 里的 key 直接当成 create(**kwargs)，OpenAI SDK 会
    因为未知参数（如 chat_template_kwargs）直接报错；放进 extra_body 才是
    真正的请求体字段（llama.cpp / vLLM 会忽略不认识的部分）。
    """

    def __init__(self, *, extra_body: dict[str, Any] | None = None, **kwargs: Any):
        self._extra_body = dict(extra_body or {})
        super().__init__(**kwargs)

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        params = super().build_chat_completion_params(params_from_context)
        if self._extra_body:
            body = dict(params.get("extra_body") or {})
            body.update(self._extra_body)
            params["extra_body"] = body
        return params


def _detect_model(base_url: str) -> str:
    """旧版行为：llm.model 为空时从 /models 取第一个模型名。"""
    try:
        response = httpx.get(f"{base_url}/models", timeout=5.0)
        response.raise_for_status()
        return str(response.json()["data"][0]["id"])
    except Exception as exc:
        raise ValueError(
            f"llm.model 未配置，且无法从 {base_url}/models 自动探测（{exc}）"
        ) from exc


def build_llm(llm_config: dict[str, Any]) -> LocalOpenAILLMService:
    """按 settings.json 的 llm 段构造 OpenAI 兼容 LLM 服务。

    llm_config 字段：base_url / api_key / model（与旧版一致）。
    可选 extra_body：合并进请求体；缺省用本地 Qwen 的关思考参数。
    """
    base_url = str(llm_config.get("base_url") or "").strip()
    api_key = str(llm_config.get("api_key") or "").strip() or "not-needed"
    model = str(llm_config.get("model") or "").strip()
    if not base_url:
        raise ValueError("settings.json 的 llm.base_url 为空")
    if not model:
        model = _detect_model(base_url)

    extra_body = llm_config.get("extra_body")
    if extra_body is None:
        extra_body = _QWEN_EXTRA_BODY

    settings = OpenAILLMService.Settings(
        model=model,
        temperature=_TEMPERATURE,
        top_p=_TOP_P,
        max_tokens=_MAX_TOKENS,
    )
    return LocalOpenAILLMService(
        api_key=api_key,
        base_url=base_url,
        settings=settings,
        extra_body=dict(extra_body) if isinstance(extra_body, dict) else {},
    )
