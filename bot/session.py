from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Awaitable, Callable
from uuid import uuid4

import httpx
from fastapi import WebSocketDisconnect
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMMessagesUpdateFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import (
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.config_store import DEFAULT_SYSTEM_PROMPT, ConfigStore, app_data_dir, persona_path
from app.memory import MemoryStore
from app.settings import settings
from .aibase_client import AIBaseClient, AIBaseClientConfig
from .aibase_llm import AIBaseLLMService
from .emotion_proc import EMOTION_SCRIPT_PROMPT, EmotionScriptProcessor
from .input_proc import LegacyInputProcessor
from .legacy import LegacyFrameSerializer
from .llm import build_llm
from .memory_proc import MemoryRecallProcessor
from .output_proc import LegacyOutputProcessor
from .relationship import RelationshipBrain, RelationshipProcessor
from .spoken_tracker import SpokenTracker
from .stt import HttpAsrProcessor
from .tts import (
    WorkerTTSService,
    build_cosyvoice3_payload,
    build_indextts2_5_payload,
)
from .turns import AsrTurnStopStrategy, TypedTurnStartStrategy
from .worker_load import Warmer, asr_loader, tts_loader

AUDIO_IN_SAMPLE_RATE = 16000  # 前端上行 PCM16 16k
AUDIO_OUT_SAMPLE_RATE = 24000  # 下行统一重采样到 24k，前端按 WAV 头播放
# 旧版 EnergyVAD 的判停阈值就是 800ms 静音，保持一致。
VAD_STOP_SECS = 0.8
VAD_START_SECS = 0.2
# ASR 往返需要时间，聚合器的兜底判停要放得比默认 5s 宽。
USER_TURN_STOP_TIMEOUT = 8.0
# 响应结束后回 idle 的宽限（客户端本地播放收尾）。
IDLE_GRACE_SECS = 1.0

_HEALTH_TIMEOUT = 2.0

# LLM 是否按“逐句 + 情绪”的 JSON 格式回答（前端/语音都不受影响，
# 模型不守格式时会自动退回纯文本直通）。EMOTION_SCRIPT=0 可关掉。
EMOTION_SCRIPT = os.getenv("EMOTION_SCRIPT", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}

# TTS 被打断时句子的音频上下文会“完成但没音频”，pipecat 会当错误抛出来，
# 这是正常现象，不要丢给前端刷屏。
_BENIGN_ERROR_MARKERS = ("completed with no audio",)


class SessionConfigError(RuntimeError):
    """会话无法建立（配置缺失或引擎不支持）。"""


def load_config() -> dict[str, Any]:
    """每个连接读一次 settings.json（UI 改动即时生效，不用重启）。

    system_prompt 保留空字符串语义：空 = 自动组合渠道卡 + persona.md。
    """
    config = ConfigStore().get()
    prompt = str(config["llm"].get("system_prompt", "")).strip()
    config["llm"]["system_prompt"] = prompt
    return config


def compose_persona_base(system_prompt: str) -> str:
    """组合身份层：空配置 → 语音渠道卡 + persona.md；自定义文本则整体覆盖。"""
    base = (system_prompt or "").strip()
    if base:
        return base
    try:
        persona = Path(persona_path()).read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning(f"persona.md 读取失败，只用渠道卡：{exc}")
        return DEFAULT_SYSTEM_PROMPT.rstrip("/no_think").rstrip()
    return f"{DEFAULT_SYSTEM_PROMPT.rstrip('/no_think').rstrip()}\n\n{persona}"


def build_system_prompt(system_prompt: str, *, emotion_script: bool = EMOTION_SCRIPT) -> str:
    """组合完整系统提示词：身份层 + 情绪输出协议。

    /no_think（Qwen3 关思考）统一放在最末尾，无论用户文本里原来写在哪。
    """
    base = compose_persona_base(system_prompt).replace("/no_think", "").rstrip()
    if not emotion_script:
        return f"{base}\n/no_think"
    return f"{base}\n\n{EMOTION_SCRIPT_PROMPT}\n/no_think"


def voice_reference_path() -> Path:
    return Path(settings.voice_data_dir) / "reference.wav"


def build_tts_service(
    config: dict[str, Any],
    warm: Callable[..., Awaitable[bool]] | None = None,
) -> WorkerTTSService:
    models = config["models"]
    engine = str(models.get("tts_engine", "indextts2_5")).strip().lower()
    instruction = str(models.get("tts_instruction", "") or "")
    reference = str(voice_reference_path())
    if engine == "indextts2_5":
        return WorkerTTSService(
            base_url=settings.index_tts_service_url,
            build_payload=build_indextts2_5_payload(
                reference_audio=reference, instruction=instruction
            ),
            name="indextts2_5",
            warm=warm,
        )
    if engine == "cosyvoice3":
        return WorkerTTSService(
            base_url=settings.cosy_tts_service_url,
            build_payload=build_cosyvoice3_payload(
                reference_audio=reference, instruction=instruction
            ),
            name="cosyvoice3",
            warm=warm,
        )
    raise SessionConfigError(
        f"Pipecat 会话暂不支持 tts_engine={engine!r}（qwen3 只能跑在旧主进程内），"
        "请在设置里改用 indextts2_5 或 cosyvoice3"
    )


async def probe_workers(config: dict[str, Any]) -> tuple[bool, bool, str | None]:
    """返回 (speech_ready, asr_loaded, load_error)。"""

    async def probe(url: str) -> dict | None:
        if not url:
            return None
        try:
            async with httpx.AsyncClient(timeout=_HEALTH_TIMEOUT) as client:
                response = await client.get(f"{url.rstrip('/')}/health")
                response.raise_for_status()
                return response.json()
        except Exception:
            return None

    engine = str(config["models"].get("tts_engine", "")).strip().lower()
    tts_url = (
        settings.cosy_tts_service_url
        if engine == "cosyvoice3"
        else settings.index_tts_service_url
    )
    asr_status, tts_status = await asyncio.gather(
        probe(settings.asr_service_url), probe(tts_url)
    )
    asr_loaded = bool(asr_status and asr_status.get("ok"))
    tts_ready = bool(tts_status and tts_status.get("ok"))
    errors = []
    if not asr_loaded:
        errors.append(f"ASR worker 不可达（{settings.asr_service_url or '未配置'}）")
    if not tts_ready:
        errors.append(f"TTS worker 不可达（{tts_url}）")
    if not voice_reference_path().is_file():
        errors.append("尚未上传音色参考音频")
    return (asr_loaded and tts_ready), asr_loaded, ("；".join(errors) or None)


async def _send_client_json(websocket: Any, message: dict) -> None:
    """直接往 WebSocket 写一条旧协议 JSON（绕开流水线，用于错误上报）。"""
    try:
        await websocket.send_text(json.dumps(message, ensure_ascii=False))
    except Exception as exc:
        logger.debug(f"client send failed: {exc}")


async def serve_voice_socket(websocket: Any) -> None:
    """完整的旧协议 WS 入口：accept → hello → 流水线会话 → 错误兜底。

    旧主进程（app.main，VOICE_ENGINE=pipecat）和独立 bot 进程共用这一份，
    两边发出去的 hello 字段完全一致。
    """
    await websocket.accept()
    session_id = uuid4().hex
    try:
        config = load_config()
    except Exception as exc:
        await _send_client_json(
            websocket,
            {"type": "error", "message": f"读取配置失败：{type(exc).__name__}: {exc}"},
        )
        await websocket.close()
        return

    ready, asr_loaded, load_error = await probe_workers(config)
    await _send_client_json(
        websocket,
        {
            "type": "hello",
            "session_id": session_id,
            "speech_ready": ready,
            "asr_loaded": asr_loaded,
            "voice_reference_ready": voice_reference_path().is_file(),
            "allow_barge_in": bool(config["models"].get("allow_barge_in", False)),
            "load_error": load_error,
        },
    )

    try:
        await run_voice_session(websocket, session_id=session_id, config=config)
    except WebSocketDisconnect:
        pass
    except SessionConfigError as exc:
        logger.warning(f"session rejected: {exc}")
        await _send_client_json(websocket, {"type": "error", "message": str(exc)})
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("voice session crashed")
        await _send_client_json(
            websocket, {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
        )
    finally:
        logger.info(f"websocket /ws closed (session {session_id})")


async def run_voice_session(
    websocket: Any, *, session_id: str, config: dict[str, Any]
) -> None:
    """跑一个完整的 WebSocket 语音会话，直到客户端断开。

    config 由调用方（bot.app）读一次 settings.json 得到，便于先发 hello。
    """
    llm_config = config["llm"]
    memory_config = config["memory"]

    asr_url = str(settings.asr_service_url or "").strip()
    if not asr_url:
        raise SessionConfigError("未配置 ASR_SERVICE_URL，无法在新流水线里做语音识别")

    # worker 的模型是懒加载的：刚重启服务、或 ASR 闲置被卸载后会回 503。
    # 这里给每个 worker 配一个“确保已加载”的钩子，用户一开口就并行预热。
    models = config["models"]
    engine = str(models.get("tts_engine", "indextts2_5")).strip().lower()
    device = str(models.get("speech_device", "cuda") or "cuda")
    tts_url = (
        settings.cosy_tts_service_url
        if engine == "cosyvoice3"
        else settings.index_tts_service_url
    )
    warmer = Warmer()
    loaders = {
        "asr": asr_loader(asr_url, device=device),
        "tts": tts_loader(
            tts_url,
            engine=engine,
            reference_audio=str(voice_reference_path()),
            device=device,
        ),
    }

    def warm_asr(*, force: bool = False) -> Awaitable[bool]:
        return warmer.warm("asr", loaders["asr"], force=force)

    def warm_tts(*, force: bool = False) -> Awaitable[bool]:
        return warmer.warm("tts", loaders["tts"], force=force)

    async def warm_all() -> None:
        await asyncio.gather(
            warmer.warm("asr", loaders["asr"]),
            warmer.warm("tts", loaders["tts"]),
        )

    tts = build_tts_service(config, warm=warm_tts)
    memory = MemoryStore(ConfigStore().directory / "memory.sqlite3")

    # 身份层：渠道卡 + persona.md（空配置自动组合），再拼情绪输出协议。
    system_prompt_text = build_system_prompt(str(llm_config["system_prompt"]))
    context = LLMContext(messages=[{"role": "system", "content": system_prompt_text}])

    # barge-in 时“实际念出了什么”的事实来源（output_proc 写入，打断处理读取）。
    spoken_tracker = SpokenTracker()
    # 互动关系状态：每回合把基调/亲密度 hint 追加到用户消息尾部。
    brain = RelationshipBrain()

    # LLM 引擎：openai（默认，pipecat OpenAI 兼容流式）| aibase（本地 ai-base CLI，
    # 会话历史跨重连持久化）。aibase 需要 vendored 的 ./aibase/bin/ai-base。
    engine = str(llm_config.get("engine", "openai") or "openai").strip().lower()
    aibase_client: AIBaseClient | None = None
    if engine == "aibase":
        from .llm import _detect_model

        base_url = str(llm_config.get("base_url") or "").strip()
        model = str(llm_config.get("model") or "").strip() or (base_url and _detect_model(base_url))
        if not base_url or not model:
            raise SessionConfigError("aibase 引擎需要 llm.base_url 和 llm.model")
        # ai-base 通过 --system FILE 注入系统提示词（persona+渠道规则+情感脚本）。
        aibase_data_dir = app_data_dir() / "aibase"
        system_file = aibase_data_dir / "system-prompt.txt"
        aibase_data_dir.mkdir(parents=True, exist_ok=True)
        system_file.write_text(system_prompt_text, encoding="utf-8")
        aibase_client = AIBaseClient(
            AIBaseClientConfig(
                base_url=base_url,
                model=str(model),
                data_dir=aibase_data_dir,
                session_id="xiaoyu",  # 固定 id：重连后新进程从磁盘恢复全部历史
                system_prompt_file=system_file,
                # Qwen3.8(Swift) 的 /no_think 在 system prompt 里不生效，会先想 1~2s 再开口；
                # llama-server 认 chat_template_kwargs.enable_thinking=false。
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        )
        await aibase_client.start()
        llm_service = AIBaseLLMService(client=aibase_client, base_system_prompt=system_prompt_text)
    else:
        llm_service = build_llm(llm_config)
    user_params = LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(start_secs=VAD_START_SECS, stop_secs=VAD_STOP_SECS)
        ),
        user_turn_strategies=UserTurnStrategies(
            start=[
                # 新语音开始即打断（旧版行为：VAD start -> interrupt + stop_audio）。
                VADUserTurnStartStrategy(enable_interruptions=True),
                # 打字输入没有 VAD，需要转录本身也能开启轮次；此时轮次已开，
                # 控制器会忽略重复的开始信号，不会重复打断。
                TypedTurnStartStrategy(use_interim=False),
            ],
            stop=[AsrTurnStopStrategy()],
        ),
        user_turn_stop_timeout=USER_TURN_STOP_TIMEOUT,
    )
    pair = LLMContextAggregatorPair(context, user_params=user_params)
    user_agg, assistant_agg = pair

    def _asr_context() -> str:
        """最近几轮对话，供 ASR 上下文偏置（同音字/专名纠偏）。"""
        try:
            msgs = [m for m in context.messages if m.get("role") in ("user", "assistant")]
            lines = []
            for m in msgs[-6:]:
                text = str(m.get("content", "")).strip().replace("\n", " ")
                # 用户消息尾部带情绪/亲密度 hint，截短后影响不大；这里只取前 80 字。
                if text:
                    lines.append(f"{m['role']}: {text[:80]}")
            return "\n".join(lines)
        except Exception:
            return ""

    input_proc = LegacyInputProcessor(on_clear=_make_clear_handler(context, aibase_client))
    stt_proc = HttpAsrProcessor(
        asr_url=asr_url,
        warm=warm_asr,
        on_speech_start=warm_all,
        context_provider=_asr_context,
    )
    memory_proc = MemoryRecallProcessor(
        memory=memory,
        config_getter=lambda: {"memory": memory_config},
    )
    relationship_proc = RelationshipProcessor(brain=brain)
    text_proc = EmotionScriptProcessor(enabled=EMOTION_SCRIPT)
    output_proc = LegacyOutputProcessor(spoken_tracker=spoken_tracker)

    transport = FastAPIWebsocketTransport(
        websocket,
        FastAPIWebsocketParams(
            serializer=LegacyFrameSerializer(),
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
            add_wav_header=False,  # WAV 头由输出处理器按句封装
            session_timeout=None,  # 会话时长交给客户端连接生命周期
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            input_proc,
            stt_proc,
            user_agg,
            memory_proc,
            relationship_proc,
            llm_service,
            text_proc,
            tts,
            output_proc,
            transport.output(),
            assistant_agg,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
            audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
            enable_metrics=False,
        ),
        idle_timeout_secs=None,  # 用户长时间不说话也不能自己退出
        enable_rtvi=False,  # 不走 RTVI 协议，前端用旧 JSON 协议
    )
    runner = WorkerRunner(handle_sigint=False, handle_sigterm=False)

    last_user_text: dict[str, str] = {"value": ""}

    @user_agg.event_handler("on_user_turn_message_added")
    async def _on_user_message(aggregator, message):
        last_user_text["value"] = str(getattr(message, "content", "") or "")

    @assistant_agg.event_handler("on_assistant_turn_stopped")
    async def _on_assistant_stopped(aggregator, message):
        content = str(getattr(message, "content", "") or "").strip()
        interrupted = bool(getattr(message, "interrupted", False))
        if interrupted:
            # barge-in：历史里只保留“真正念出来的部分”，否则下一轮模型会
            # 接着没人听过的内容说。镜像 context 和 aibase 真历史都截断。
            spoken = spoken_tracker.spoken
            await _truncate_context_to_spoken(context, input_proc, spoken)
            brain.observe_assistant_reply(spoken)
            if aibase_client is not None:
                await aibase_client.truncate_last_assistant(spoken)
            return
        brain.observe_assistant_reply(content)
        if not content or not last_user_text["value"]:
            return
        if not memory_config.get("enabled", True):
            return
        try:
            await asyncio.to_thread(
                memory.add_turn, session_id, last_user_text["value"], content
            )
        except Exception as exc:  # 记忆失败不影响对话
            logger.warning(f"memory write failed: {exc}")

    disconnected = asyncio.Event()

    @worker.event_handler("on_pipeline_error")
    async def _on_pipeline_error(worker_self, frame):
        # 流水线里的 ErrorFrame 只往上走，不会经过输出处理器，
        # 所以在 worker 这一层把真正的错误转成旧协议的 error 消息。
        error = getattr(frame, "error", None)
        text = str(error) if error else "未知错误"
        if any(marker in text for marker in _BENIGN_ERROR_MARKERS):
            logger.debug(f"benign pipeline error ignored: {text.strip()}")
            return
        logger.warning(f"pipeline error: {text.strip()}")
        await _send_client_json(websocket, {"type": "error", "message": text.strip()})

    @transport.event_handler("on_client_disconnected")
    async def _on_client_disconnected(transport, client):
        logger.info("client disconnected, ending voice session")
        disconnected.set()

    @transport.event_handler("on_client_connected")
    async def _on_client_connected(transport, client):
        logger.info("client connected, pipeline started")

    async def _wait_for_disconnect() -> None:
        await disconnected.wait()
        await runner.cancel()

    watch_task = asyncio.create_task(_wait_for_disconnect())
    logger.info(
        f"voice session {session_id} started "
        f"(tts={tts._base_url}, asr={asr_url})"
    )
    try:
        await runner.add_workers(worker)
        await runner.run()
    finally:
        watch_task.cancel()
        await asyncio.gather(watch_task, return_exceptions=True)
        if aibase_client is not None:
            await aibase_client.close()
        logger.info(f"voice session {session_id} finished")


def _make_clear_handler(context: LLMContext, aibase_client: AIBaseClient | None = None):
    """清空会话上下文：旧协议 clear = 打断 + 丢掉历史（连带记忆注入）。

    只保留第 0 条主系统提示（记忆召回会临时插入额外 system 消息）；
    aibase 引擎下同时清空 ai-base 侧的真历史（镜像与真历史保持一致）。
    """

    async def handler(processor: LegacyInputProcessor) -> None:
        messages = list(context.messages)
        kept = messages[:1] if messages and messages[0].get("role") == "system" else []
        await processor.push_frame(
            LLMMessagesUpdateFrame(messages=kept, run_llm=False)
        )
        if aibase_client is not None:
            try:
                await aibase_client.reset()
            except Exception as exc:  # clear 失败不影响打断本身
                logger.warning(f"aibase reset failed on clear: {exc}")

    return handler


async def _truncate_context_to_spoken(
    context: LLMContext, input_proc: LegacyInputProcessor, spoken: str
) -> None:
    """barge-in 截断：把最后一条 assistant 消息改成“实际念出的文本”。

    - spoken 为空且尾部是 assistant → 整条删除（一个字都没被听到）；
    - spoken 非空 → 替换尾部 assistant 的 content，没有则补一条；
    - spoken 为空且尾部不是 assistant → 历史本来就干净，不动。
    """
    messages = list(context.messages)
    last_is_assistant = bool(messages) and messages[-1].get("role") == "assistant"
    if not spoken:
        if not last_is_assistant:
            return
        messages.pop()
    else:
        if last_is_assistant:
            messages[-1] = {**messages[-1], "content": spoken}
        else:
            messages.append({"role": "assistant", "content": spoken})
    await input_proc.push_frame(LLMMessagesUpdateFrame(messages=messages, run_llm=False))
