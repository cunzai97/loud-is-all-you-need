from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from .config_store import DEFAULT_SYSTEM_PROMPT


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.configured_model = model
        self.system_prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
        self._client = self._new_client()
        self._model_name: str | None = model or None

    def _new_client(self) -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(180.0, connect=10.0))

    async def configure(
        self,
        base_url: str,
        api_key: str = "",
        model: str = "",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        old = self._client
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.configured_model = model
        self.system_prompt = system_prompt.strip() or DEFAULT_SYSTEM_PROMPT
        self._model_name = model or None
        self._client = self._new_client()
        await old.aclose()

    async def close(self) -> None:
        await self._client.aclose()

    async def model_name(self) -> str:
        if self._model_name:
            return self._model_name
        response = await self._client.get(f"{self.base_url}/models")
        response.raise_for_status()
        self._model_name = response.json()["data"][0]["id"]
        return self._model_name

    async def stream(
        self, messages: list[dict[str, str]], cancel: asyncio.Event
    ) -> AsyncIterator[str]:
        payload = {
            "model": await self.model_name(),
            "messages": [{"role": "system", "content": self.system_prompt}, *messages],
            "temperature": 0.65,
            "top_p": 0.9,
            "max_tokens": 512,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_budget_tokens": 0,
        }
        async with self._client.stream(
            "POST", f"{self.base_url}/chat/completions", json=payload
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if cancel.is_set():
                    return
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    return
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content", "")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if delta:
                    yield delta

    async def healthy(self) -> bool:
        if self.base_url.startswith("https://api.openai.com") and not self.api_key:
            return False
        try:
            response = await self._client.get(f"{self.base_url}/models")
            return response.is_success
        except httpx.HTTPError:
            return False
