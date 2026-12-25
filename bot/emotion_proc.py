"""LLM 结构化输出 → 逐句朗读文本 + 情绪。

约定模型输出（字段顺序固定：emotion / alpha 在 text 之前，这样 text 的
右引号一到就能立刻成句送给 TTS，不必等整个 JSON 收完）：

    {"say":[{"emotion":"轻声笑着","alpha":0.7,"text":"这一句要念出来的话。"}, ...]}

这个 processor 放在 LLM 与 TTS 之间：

- 边收边解析，每读完一个 text 就推 EmotionTextFrame（TTS 立刻开合）；
- 同时把干净文本作为 assistant_delta 发给前端（前端不会看到 JSON）；
- 模型不守格式时自动降级为“纯文本直通”（等同旧行为），保证还能说话。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.text.base_text_aggregator import AggregationType

from .frames import EmotionTextFrame
from .text_proc import LegacyTextProcessor

ALPHA_MIN, ALPHA_MAX = 0.35, 0.95
DEFAULT_ALPHA = 0.6

# 追加到用户系统提示词后面的输出协议。字段顺序不能改（见模块 docstring）。
EMOTION_SCRIPT_PROMPT = """
【输出格式】每次回答都必须是一个 JSON 对象，不要输出任何 JSON 以外的内容，也不要加代码块标记：
{"say":[{"emotion":"一句简短的中文语气描述","alpha":0.6,"text":"要念出来的一句话。"}]}

规则：
- say 里放 1~3 个对象，每个对象就是一口气念完的一句话，按顺序朗读；
- 字段顺序必须是 emotion、alpha、text，不要调换；
- emotion 写“怎么说”而不是“说了什么”，用生动具体的语气词：兴奋、开心打趣、惊讶、有点委屈、撒娇哼唧、认真解释、轻声安慰、小声嘟囔、憋着笑、着急催促；
- 每句情绪必须贴合内容，相邻句子通常要换调（比如提问→回答、抱怨→安慰），别整段同一个词；只有内容真的平淡时才用平静；alpha 一律写 0.6（真正的强度由语气词决定）；
- text 里只放要念出来的话，不要出现 JSON、括号说明、Markdown 或表情符号；
- 数字、缩写写成中文口语读法（例如 3 个 → 三个）。
""".strip()

_TEXT_KEY_RE = re.compile(r'"text"\s*:\s*"', re.S)
_EMOTION_RE = re.compile(r'"emotion"\s*:\s*"((?:[^"\\]|\\.)*)"')
_ALPHA_RE = re.compile(r'"alpha"\s*:\s*(-?[0-9]*\.?[0-9]+)')


def _string_end(buf: str, start: int) -> int:
    """返回从 start 开始的 JSON 字符串的右引号位置；没收完返回 -1。"""
    i = start
    while i < len(buf):
        ch = buf[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i
        i += 1
    return -1


def _decode(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except Exception:
        return raw


def _clean_emotion(raw: str | None) -> str:
    if not raw:
        return ""
    text = _decode(raw).strip()
    # 模型偶尔会写成“情绪：开心”或带引号
    text = re.sub(r"^[^：:]{0,6}[：:]\s*", "", text)
    return text.strip(" \"'“”")[:40]


def _clamp_alpha(value: float | None) -> float:
    if value is None:
        return DEFAULT_ALPHA
    return max(ALPHA_MIN, min(ALPHA_MAX, float(value)))


@dataclass
class Segment:
    text: str
    emotion: str
    alpha: float


def extract_segments(buf: str, cursor: int) -> tuple[list[Segment], int]:
    """从 buf[cursor:] 里取出所有已经收完整的分句。"""
    segments: list[Segment] = []
    while True:
        match = _TEXT_KEY_RE.search(buf, cursor)
        if match is None:
            break
        start = match.end()
        end = _string_end(buf, start)
        if end < 0:
            break  # 这句还没收完，等下一个 chunk
        text = _decode(buf[start:end]).strip()
        head_start = buf.rfind("{", cursor, match.start())
        head = buf[head_start : match.start()] if head_start >= 0 else ""
        emotion_match = _EMOTION_RE.search(head)
        alpha_match = _ALPHA_RE.search(head)
        if text:
            segments.append(
                Segment(
                    text=text,
                    emotion=_clean_emotion(emotion_match.group(1) if emotion_match else None),
                    alpha=_clamp_alpha(float(alpha_match.group(1)) if alpha_match else None),
                )
            )
        cursor = end + 1
    return segments, cursor


class EmotionScriptProcessor(LegacyTextProcessor):
    """结构化输出解析；解析不了就退回纯文本直通。"""

    def __init__(self, *, enabled: bool = True, **kwargs):
        super().__init__(**kwargs)
        self._enabled = enabled
        self._mode: str | None = None  # None=未定, "structured", "plain"
        self._buf = ""
        self._cursor = 0
        self._emitted = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, LLMFullResponseStartFrame):
            self._reset()
            await super().process_frame(frame, direction)
            return

        if isinstance(frame, LLMTextFrame):
            if not self._enabled or self._mode == "plain":
                await super().process_frame(frame, direction)
                return
            if self._first_token_at is None:
                # 首字时延：结构化模式下文本被我们吃掉再重发，
                # LegacyTextProcessor 自己计不到，所以在这里打点。
                self._first_token_at = time.perf_counter()
            self._buf += frame.text
            if self._mode is None and not self._decide_mode():
                return
            if self._mode == "plain":
                await self._flush_plain()
                return
            await self._drain()
            return

        if isinstance(frame, LLMFullResponseEndFrame):
            await self._finish()
            self._reset()
            await super().process_frame(frame, direction)
            return

        await super().process_frame(frame, direction)

    def _reset(self) -> None:
        self._mode = None
        self._buf = ""
        self._cursor = 0
        self._emitted = 0

    def _decide_mode(self) -> bool:
        """看开头判断模型有没有按格式来；判断不了就再等等。"""
        head = self._buf.lstrip()
        if not head:
            return False
        if head.startswith(("{", "[")) or head.startswith("```"):
            self._mode = "structured"
            return True
        if len(head) >= 2 and not head.startswith('"'):
            self._mode = "plain"
            return True
        return False

    async def _drain(self) -> None:
        segments, cursor = extract_segments(self._buf, self._cursor)
        self._cursor = cursor
        for segment in segments:
            self._emitted += 1
            await self._say(segment)

    async def _say(self, segment: Segment) -> None:
        await self._send({"type": "assistant_delta", "text": segment.text})
        await self.push_frame(
            EmotionTextFrame(
                segment.text,
                AggregationType.SENTENCE,
                raw_text=segment.text,
                emotion=segment.emotion,
                alpha=segment.alpha,
            )
        )

    async def _flush_plain(self) -> None:
        """降级模式：把已经攒下的文本原样吐出去，之后逐帧直通。"""
        pending, self._buf = self._buf, ""
        if pending:
            await self._send({"type": "assistant_delta", "text": pending})
            await self.push_frame(LLMTextFrame(pending))

    async def _finish(self) -> None:
        if not self._enabled or self._mode == "plain":
            return
        if self._mode is None:
            # 一次都没判定过：短回复 / 空回复
            if not self._buf.strip():
                return
            self._mode = "structured" if self._buf.lstrip().startswith(("{", "[")) else "plain"
            if self._mode == "plain":
                await self._flush_plain()
                return
        await self._drain()
        if self._emitted:
            return
        # 格式崩了（JSON 被截断、字段顺序反了……）：尽力抢救出句子，
        # 实在不行就按纯文本念，总比不回答强。
        segments, _ = extract_segments(self._buf, 0)
        for segment in segments:
            self._emitted += 1
            await self._say(segment)
        if self._emitted:
            return
        salvaged = _salvage_text(self._buf)
        if salvaged:
            await self._say(Segment(text=salvaged, emotion="", alpha=DEFAULT_ALPHA))


def _salvage_text(buf: str) -> str:
    """从一坨坏 JSON 里抠出能念的内容。

    能走到这里说明一条完整的 text 值都没找到，所以基本就是最后一句被
    截断了 —— 那就只把残留的那半句念出来，别把 JSON 字段名一起读了。
    """
    text = buf.strip()
    if not text:
        return ""
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"```$", "", text).strip()
    if text.startswith(("{", "[")):
        match = _TEXT_KEY_RE.search(text, text.rfind('"text"') if '"text"' in text else 0)
        if match is not None:
            tail = _decode(text[match.end() :])
            return tail.strip().strip("\"'").strip()[:400]
        # 连 text 键都没有：把 JSON 结构字符抠掉当正文
        text = re.sub(r'"[a-zA-Z_]+\s*:\s*', "", text)
        text = re.sub(r"[{}\[\]\"]", "", text)
        text = re.sub(r"\s+", " ", text)
    return text.strip()[:400]


__all__ = ["EMOTION_SCRIPT_PROMPT", "EmotionScriptProcessor", "Segment", "extract_segments"]
