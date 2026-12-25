"""AIBaseLLMService：把 ai-base CLI（JSONL 长驻子进程）接进 pipecat 流水线。

与 OpenAILLMService 同契约：LLMContextFrame → Start/End 帧 + LLMTextFrame 流；
InterruptionFrame → in-band cancel（ai-base 取消本次生成并继续存活，会话历史
由 ai-base 自己持久化）。

prompt 文本 = 【相关记忆】块（若 memory_proc 注入了）+ 最新用户消息（尾部已带
关系 hint 行）。ai-base 的 --system 是启动时固定的，没有逐回合 system 更新请求，
所以这两样都拼进当前 user 轮次——对模型语义等价。

对话历史的权威在 ai-base（跨重连持久化）；pipecat LLMContext 只是镜像，供
内存查询、clear 和打断截断的帧协议使用。
"""

from __future__ import annotations

from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService

from .aibase_client import AIBaseClient


class AIBaseLLMService(LLMService):
    def __init__(self, *, client: AIBaseClient, base_system_prompt: str = "", **kwargs: Any):
        super().__init__(**kwargs)
        self._client = client
        self._base_system = (base_system_prompt or "").rstrip()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self._generate(frame.context)
            except Exception as exc:  # 子进程死亡/协议错误等
                logger.warning(f"aibase llm error: {exc}")
                await self.push_error(error_msg=f"Error during completion: {exc}", exception=exc)
            finally:
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)

    async def _handle_interruptions(self, frame: InterruptionFrame) -> None:
        # in-band 取消：ai-base 停止生成并保留会话，_generate 的 deltas() 随之结束。
        try:
            await self._client.cancel()
        except Exception as exc:
            logger.warning(f"aibase cancel failed: {exc}")

    async def _generate(self, context: LLMContext) -> None:
        text = self._compose_prompt_text(context.messages)
        logger.debug(f"aibase llm prompt ({len(text)} chars): {text[:100]!r}")
        if not text.strip():
            return
        run = await self._client.prompt(text)
        try:
            async for delta in run.deltas():
                await self._push_llm_text(delta)
        finally:
            status = getattr(run, "status", "")
            if isinstance(status, str) and status.startswith("error"):
                logger.warning(f"aibase run ended with {status}")

    def _compose_prompt_text(self, messages: list[dict[str, Any]]) -> str:
        """最新用户消息（含尾部 hint）+ 可选记忆块前缀。"""
        last_user = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content")
                last_user = str(content) if isinstance(content, str) else ""
                break
        memory_block = self._memory_delta(messages)
        parts = []
        if memory_block:
            parts.append(f"【相关记忆】\n{memory_block}")
        parts.append(last_user.strip())
        return "\n\n".join(p for p in parts if p)

    def _memory_delta(self, messages: list[dict[str, Any]]) -> str:
        """MemoryRecallProcessor 把召回块追加在首条 system 消息尾部；这里取增量。"""
        if not messages or messages[0].get("role") != "system":
            return ""
        content = messages[0].get("content")
        if not isinstance(content, str) or not self._base_system:
            return ""
        if len(content) <= len(self._base_system):
            return ""
        delta = content[len(self._base_system):]
        # memory_proc 的注入格式是 f"{原内容}\n\n{记忆块}"，去掉前导空白。
        return delta.strip()
