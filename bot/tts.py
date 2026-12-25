from __future__ import annotations

import asyncio
import os
from collections import deque
from typing import Any, Awaitable, Callable

import httpx
from loguru import logger

from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

from .emotion_map import emotion_vector
from .frames import EmotionTextFrame

DEFAULT_ALPHA = 0.6
ALPHA_MIN, ALPHA_MAX = 0.35, 0.95

# "vector"：直接把语气词映射成 8 维情感向量（默认，稳定、不会一惊一炸）；
# "text"：旧行为，把语气描述交给模型内部的 QwenEmotion 文本判定。
INDEX_TTS_EMOTION_MODE = os.getenv("INDEX_TTS_EMOTION_MODE", "vector").strip().lower()

# (text, emotion, alpha) -> worker 请求体
PayloadBuilder = Callable[[str, str, float], dict]


def _clamp_alpha(alpha: float) -> float:
    try:
        value = float(alpha)
    except (TypeError, ValueError):
        return DEFAULT_ALPHA
    return max(ALPHA_MIN, min(ALPHA_MAX, value))


def build_indextts2_5_payload(
    *, reference_audio: str, instruction: str = ""
) -> PayloadBuilder:
    """IndexTTS-2.5 worker（8767）/synthesize 参数（旧 app/speech.py + 逐句情绪）。

    emotion 是这一句的情绪描述（来自 LLM 结构化输出）。默认模式下它被
    `bot.emotion_map` 映射成 8 维情感向量：情绪幅度可控、句间稳定。

    为什么不用文本情感模式：模型内部的 QwenEmotion 是“文本情感分类”模型，
    把正文和语气描述一起交给它时，它会主要给正文分类（正文写“发火”就判
    angry 0.85），于是情绪在句间大幅摆动——听感就是“一惊一炸”。
    """

    def build(text: str, emotion: str = "", alpha: float = DEFAULT_ALPHA) -> dict:
        style = (emotion or "").strip() or instruction.strip()
        payload = {
            "text": text,
            "reference_audio": reference_audio,
            "language": "ZH",
            "duration_factor": 1.0,
        }
        if INDEX_TTS_EMOTION_MODE == "text":
            payload.update(
                {
                    "auto_emotion": True,
                    "emotion_text": style or None,
                    "emotion_alpha": _clamp_alpha(alpha),
                }
            )
        else:
            # 向量即最终强度，alpha 固定 1.0（模型会把向量按 alpha 缩放）。
            payload.update(
                {
                    "auto_emotion": False,
                    "emotion_vector": emotion_vector(style),
                    "emotion_alpha": 1.0,
                }
            )
        return payload

    return build


def build_cosyvoice3_payload(
    *, reference_audio: str, instruction: str = ""
) -> PayloadBuilder:
    """Fun-CosyVoice3 worker（8768）/synthesize 参数，与旧 app/speech.py 一致。

    这个引擎没有逐句情绪参数，emotion 只当附加的风格描述拼进 instruction。
    """

    def build(text: str, emotion: str = "", alpha: float = DEFAULT_ALPHA) -> dict:
        style = "；".join(part for part in (instruction.strip(), (emotion or "").strip()) if part)
        return {
            "text": text,
            "reference_audio": reference_audio,
            "instruction": style,
            "speed": 1.0,
        }

    return build


class WorkerTTSService(TTSService):
    """请求/响应式 TTS：把整句 POST 给本地 TTS worker，拿回完整 WAV。

    worker 返回 WAV（RIFF 头 + PCM16），基类负责去头、重采样到流水线
    输出采样率并切成音频帧；TTSStarted/TTSStopped 帧由基类自动推送。
    """

    def __init__(
        self,
        *,
        base_url: str,
        build_payload: PayloadBuilder,
        name: str = "worker-tts",
        timeout: float = 120.0,
        warm: Callable[..., Awaitable[bool]] | None = None,
        **kwargs: Any,
    ):
        kwargs.setdefault("push_start_frame", True)
        kwargs.setdefault("push_stop_frames", True)
        # 合成期间队列是空的，基类超过 stop_frame_timeout_s 收不到东西就会
        # 认为这句“没声音”并把上下文收掉（音频随后到达也白搭）。所以取小值
        # + 合成期间主动续命，让停止帧只负责“真的结束了”这个判断。
        kwargs.setdefault("stop_frame_timeout_s", 0.5)
        # 每句一个音频上下文：这样每句都有自己的 TTSStartedFrame，输出侧能
        # 逐句下发（带各自的文本、情绪、时延），前端也能拿到第一句就开声。
        # 注意：这与 TOKEN 流式模式不适配，但我们推的是整句文本。
        kwargs.setdefault("reuse_context_id_within_turn", False)
        settings = kwargs.pop("settings", None) or TTSSettings(
            model=base_url, voice=None, language=None
        )
        super().__init__(settings=settings, name=name, **kwargs)
        self._base_url = base_url.rstrip("/")
        self._build_payload = build_payload
        self._timeout = timeout
        self._warm = warm
        self._client: httpx.AsyncClient | None = None
        # context_id 是在 _push_tts_frames 里现生成的，run_tts 只看得到文本，
        # 所以按推送顺序把（文本, 情绪）排个队，合成时按文本取回。
        self._emotions: deque[tuple[str, str, float]] = deque()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, EmotionTextFrame):
            self._emotions.append((frame.text.strip(), frame.emotion, frame.alpha))
            while len(self._emotions) > 8:
                self._emotions.popleft()  # 打断/跳句造成的漂移，别越攒越多
        await super().process_frame(frame, direction)

    def _take_emotion(self, text: str) -> tuple[str, float]:
        key = text.strip()
        for index, (queued, emotion, alpha) in enumerate(self._emotions):
            if queued == key:
                del self._emotions[index]
                return emotion, alpha
        if self._emotions:
            _, emotion, alpha = self._emotions.popleft()
            return emotion, alpha
        return "", DEFAULT_ALPHA

    async def setup(self, setup: Any) -> None:
        await super().setup(setup)
        self._client = httpx.AsyncClient()

    async def cleanup(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        await super().cleanup()

    async def _post_synthesize(self, text: str, emotion: str, alpha: float, context_id: str) -> Any:
        return await self._with_keepalive(
            self._client.post(
                f"{self._base_url}/synthesize",
                json=self._build_payload(text, emotion, alpha),
                timeout=self._timeout,
            ),
            context_id,
        )

    async def run_tts(self, text: str, context_id: str):
        if self._client is None:
            raise RuntimeError("TTS client not ready")
        emotion, alpha = self._take_emotion(text)
        logger.debug(f"{self.name}: synthesize [{text}] emotion={emotion!r} alpha={alpha}")
        if self._warm is not None:
            # worker 可能还没加载模型（刚重启、或本会话第一次说话）：
            # 加载期间同样要续命，否则这句会被当成“没声音”提前收尾。
            await self._with_keepalive(self._warm(), context_id)
        response = await self._post_synthesize(text, emotion, alpha, context_id)
        if response.status_code == 503 and self._warm is not None:
            logger.info(f"{self.name}: worker 未加载（503），加载后重试")
            await self._with_keepalive(self._warm(force=True), context_id)
            response = await self._post_synthesize(text, emotion, alpha, context_id)
        if response.is_error:
            try:
                detail = str(response.json().get("detail", "")).strip()
            except Exception:
                detail = ""
            if detail:
                raise RuntimeError(detail)
            response.raise_for_status()
        wav = response.content
        logger.debug(f"{self.name}: synthesized {len(wav)} bytes for context {context_id}")

        async def chunks():
            yield wav

        async for frame in self._stream_audio_frames_from_iterator(
            chunks(), strip_wav_header=True, context_id=context_id
        ):
            yield frame

    async def _with_keepalive(self, coro: Any, context_id: str) -> Any:
        """等 worker 合成的同时给音频上下文续命，别再被超时提前收尾。"""
        refresh = getattr(self, "_refresh_audio_context", None)
        task = asyncio.ensure_future(coro)
        interval = max(0.1, float(self._stop_frame_timeout_s) / 2)
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=interval)
                if done:
                    return task.result()
                if refresh is not None:
                    refresh(context_id)
        finally:
            if not task.done():
                task.cancel()
