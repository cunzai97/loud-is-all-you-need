from __future__ import annotations

import copy
from typing import Any, Callable

from loguru import logger

from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class MemoryRecallProcessor(FrameProcessor):
    """在 LLM 运行前把记忆召回结果注入上下文。

    与旧版语义一致：用最后一句用户消息作为查询，MemoryStore.recall() 召回
    历史片段，MemoryStore.prompt() 生成中文记忆块。

    注入形式是**追加到开头那条 system 消息里**，不是新增一条 system 消息：
    不少本地 chat template（如 llama.cpp 上的 Qwen 模板）只允许开场一条
    system 消息，多一条就整个请求 500（"System message must be at the
    beginning"）。

    注入的是上下文的浅拷贝，不污染会话本身的历史，避免召回的文本在
    长会话里越堆越多。
    """

    def __init__(
        self,
        *,
        memory: Any,
        config_getter: Callable[[], dict],
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self._memory = memory
        self._config_getter = config_getter

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            frame = self._with_memory(frame)

        await self.push_frame(frame, direction)

    def _with_memory(self, frame: LLMContextFrame) -> LLMContextFrame:
        try:
            cfg = self._config_getter().get("memory", {})
            if not cfg.get("enabled", True):
                return frame
            messages = list(frame.context.messages)
            last_user_idx = None
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    last_user_idx = i
                    break
            if last_user_idx is None:
                return frame
            query = str(messages[last_user_idx].get("content", ""))
            if not query.strip():
                return frame
            items = self._memory.recall(query, int(cfg.get("recall_limit", 4)))
            if not items:
                return frame
            prompt = self._memory.prompt(items)
            if not prompt:
                return frame
            messages = self._inject(messages, prompt)
            context = copy.copy(frame.context)
            context._messages = messages  # 只替换消息列表，工具等其余状态沿用
            return LLMContextFrame(context=context, speculation=frame.speculation)
        except Exception as exc:
            logger.warning(f"memory recall failed: {exc}")
            return frame

    @staticmethod
    def _inject(messages: list, prompt: str) -> list:
        """把记忆块追加到首条 system 消息（没有则新建一条）。"""
        if messages and messages[0].get("role") == "system":
            head = messages[0]
            content = head.get("content")
            if isinstance(content, list):
                merged = [*content, {"type": "text", "text": prompt}]
            else:
                merged = f"{content}\n\n{prompt}" if content else prompt
            return [{**head, "content": merged}, *messages[1:]]
        return [{"role": "system", "content": prompt}, *messages]
