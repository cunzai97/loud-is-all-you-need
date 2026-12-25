"""互动关系状态：把微信网关的拟人化状态机移植到语音流水线。

设计沿用 pi-weixin-gateway/src/relationship.ts：
- 5 种互动基调（calm/focused/supportive/playful/affectionate），用本地 embedding
  服务对最近用户消息做原型相似度分类，带滞回阈值防抖；
- 亲密度 0–3（高置信 affectionate 时 +1）；“主人”称呼冷却（助手刚用过则禁 3 轮）；
- hint 行**追加在最新用户消息尾部**而不是系统提示词里：系统提示词每回合变
  会打断 llama.cpp 服务端的 KV/prompt-cache 前缀复用，而用户消息尾部本来
  每回合都在变。

状态落盘到数据目录（relationship-state.v1.json），跨重启保留亲密度和冷却。
embedding 服务不可用时静默保持上一轮基调，不影响对话。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from loguru import logger
from pipecat.frames.frames import Frame, LLMContextFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# 与微信网关一致的基调定义（guidance/examples 是分类原型，改动会触发重算）。
MODES: dict[str, dict[str, Any]] = {
    "calm": {
        "label": "平静自然",
        "guidance": "自然接住当下内容即可，不必刻意制造情绪、追问或撒娇。",
        "examples": ["嗯，我刚忙完。", "今天还行，没什么特别的。", "我在路上，晚点再说。", "刚吃完饭，准备歇会儿。"],
    },
    "focused": {
        "label": "专注可靠",
        "guidance": "先把事情说清楚、给有用判断；不要为了亲密感插入撒娇语气。",
        "examples": ["帮我看下这段代码为什么报错。", "这个方案你觉得怎么选？", "我得先把这个问题处理掉。", "这个命令执行后结果不对。"],
    },
    "supportive": {
        "label": "温和共情",
        "guidance": "先回应具体感受，少讲空泛道理，也别急着替潘潘解决一切。",
        "examples": ["今天真的有点累，不太想说话。", "这件事让我挺难受的。", "我有点烦，什么都不想干。", "刚才被说了一顿，心情很差。"],
    },
    "playful": {
        "label": "轻松调皮",
        "guidance": "可以接梗或轻微逗潘潘，但别连续损人，也不必强行把话题拉长。",
        "examples": ["哈哈你又开始了。", "你猜猜看？", "今天把对面打懵了。", "我刚刚差点笑死。", "又被虐了，不过手感还在。"],
    },
    "affectionate": {
        "label": "温柔亲近",
        "guidance": "可以自然亲近或稍微粘一点，但不突然过甜，也不表现成没有主见。",
        "examples": ["今天有点想你。", "想被你哄一下。", "主人今天在干嘛？", "现在就想和你说说话。"],
    },
}
MODE_ORDER = list(MODES)

DEFAULT_EMBEDDING_URL = "http://127.0.0.1:8081/embedding"
EMBEDDING_TIMEOUT_MS = 1500
SWITCH_SCORE = 0.62
SWITCH_MARGIN = 0.045
MAX_RECENT_MESSAGES = 4


def _embedding_url() -> str | None:
    url = os.getenv("RELATIONSHIP_EMBEDDING_URL", DEFAULT_EMBEDDING_URL).strip()
    return url or None


@dataclass
class RelationshipState:
    version: int = 1
    mode: str = "calm"
    closeness: int = 1
    nickname_cooldown_turns: int = 0
    recent_user_messages: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "version": self.version,
            "mode": self.mode,
            "closeness": self.closeness,
            "nicknameCooldownTurns": self.nickname_cooldown_turns,
            "recentUserMessages": self.recent_user_messages,
        }

    @classmethod
    def from_json(cls, raw: dict) -> "RelationshipState":
        mode = str(raw.get("mode") or "calm")
        if mode not in MODES:
            mode = "calm"
        recent = [str(x).strip() for x in (raw.get("recentUserMessages") or []) if str(x).strip()]
        return cls(
            version=int(raw.get("version") or 1),
            mode=mode,
            closeness=max(0, min(3, int(raw.get("closeness", 1)))),
            nickname_cooldown_turns=max(0, int(raw.get("nicknameCooldownTurns", 0))),
            recent_user_messages=recent[-MAX_RECENT_MESSAGES:],
        )


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    ma = sum(x * x for x in a) ** 0.5
    mb = sum(y * y for y in b) ** 0.5
    if not ma or not mb:
        return 0.0
    return dot / (ma * mb)


def _vector_from(payload_item: Any) -> list[float] | None:
    """llama-server /embedding 返回 {"index":i,"embedding":[[...]]}（嵌套一层）。"""
    candidate = payload_item.get("embedding") if isinstance(payload_item, dict) else payload_item
    while isinstance(candidate, list) and len(candidate) == 1 and isinstance(candidate[0], list):
        candidate = candidate[0]
    if isinstance(candidate, list) and all(isinstance(x, (int, float)) for x in candidate):
        return [float(x) for x in candidate]
    return None


class RelationshipBrain:
    """分类状态机 + 落盘。asyncio 安全（单事件循环内使用）。"""

    def __init__(self, data_dir: Path | None = None):
        from app.config_store import app_data_dir

        self._dir = data_dir or app_data_dir()
        self._state_file = self._dir / "relationship-state.v1.json"
        self._proto_file = self._dir / "relationship-prototypes.v1.json"
        self.state = self._load_state()
        self._protos: dict[str, list[float]] | None = None
        self._lock = asyncio.Lock()

    def _load_state(self) -> RelationshipState:
        try:
            return RelationshipState.from_json(json.loads(self._state_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return RelationshipState()

    async def _save_state(self) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            tmp = self._state_file.with_suffix(f".tmp-{os.getpid()}")
            tmp.write_text(json.dumps(self.state.to_json(), ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._state_file)
        except OSError as exc:
            logger.warning(f"relationship state save failed: {exc}")

    @staticmethod
    def _fingerprint() -> str:
        blob = json.dumps([MODES[m]["examples"] for m in MODE_ORDER], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    async def _embed(self, texts: list[str]) -> list[list[float]] | None:
        url = _embedding_url()
        if not url:
            return None
        timeout = EMBEDDING_TIMEOUT_MS / 1000.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            # llama-server 的 /embedding 端点收 {"content": [...]}（与微信网关一致）。
            response = await client.post(url, json={"content": texts})
            response.raise_for_status()
            payload = response.json()
        vectors = [_vector_from(item) for item in (payload if isinstance(payload, list) else [payload])]
        if any(v is None for v in vectors):
            raise ValueError("embedding service returned no usable vector")
        return vectors  # type: ignore[return-value]

    async def _prototype_vectors(self) -> dict[str, list[float]] | None:
        if self._protos is not None:
            return self._protos
        fingerprint = self._fingerprint()
        try:
            cached = json.loads(self._proto_file.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint and isinstance(cached.get("vectors"), dict):
                self._protos = {k: [float(x) for x in v] for k, v in cached["vectors"].items()}
                return self._protos
        except (OSError, ValueError):
            pass
        keys = [f"{m}:{i}" for m in MODE_ORDER for i in range(len(MODES[m]["examples"]))]
        vectors = await self._embed([ex for m in MODE_ORDER for ex in MODES[m]["examples"]])
        value = dict(zip(keys, vectors))
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            tmp = self._proto_file.with_suffix(f".tmp-{os.getpid()}")
            tmp.write_text(json.dumps({"version": 1, "fingerprint": fingerprint, "vectors": value}), encoding="utf-8")
            os.replace(tmp, self._proto_file)
        except OSError:
            pass
        self._protos = value
        return value

    async def _classify(self, text: str) -> dict | None:
        if not text.strip():
            return None
        try:
            [query], prototypes = await asyncio.gather(
                self._embed([text.strip()]), self._prototype_vectors()
            )
        except Exception as exc:  # embedding 不可用 → 保持上一轮基调
            logger.debug(f"relationship classify unavailable: {exc}")
            return None
        if prototypes is None:
            return None
        scores = []
        for mode in MODE_ORDER:
            sims = sorted(
                (_cosine(query, prototypes[f"{mode}:{i}"]) for i in range(len(MODES[mode]["examples"]))),
                reverse=True,
            )
            top = (sims[0] + (sims[1] if len(sims) > 1 else sims[0])) / 2
            scores.append((mode, top))
        scores.sort(key=lambda item: item[1], reverse=True)
        winner_mode, winner_score = scores[0]
        runner_up = scores[1][1] if len(scores) > 1 else 0.0
        margin = winner_score - runner_up
        confidence = (
            "high"
            if winner_score >= SWITCH_SCORE and margin >= SWITCH_MARGIN
            else "medium"
            if winner_score >= 0.54 and margin >= 0.02
            else "low"
        )
        return {
            "mode": winner_mode,
            "score": winner_score,
            "runnerUpScore": runner_up,
            "confidence": confidence,
        }

    async def update_user_message(self, text: str) -> None:
        """一条新的用户消息进来：更新基调/亲密度（滞回防抖）。"""
        async with self._lock:
            state = self.state
            state.nickname_cooldown_turns = max(0, state.nickname_cooldown_turns - 1)
            recent = [m for m in [*state.recent_user_messages, text.strip()] if m]
            state.recent_user_messages = recent[-MAX_RECENT_MESSAGES:]
            classification = await self._classify("\n".join(recent))
            if classification and classification["confidence"] != "low":
                changing = classification["mode"] != state.mode
                strong_enough = (
                    classification["score"] >= SWITCH_SCORE
                    and classification["score"] - classification["runnerUpScore"] >= SWITCH_MARGIN
                )
                if not (changing and not strong_enough):
                    state.mode = classification["mode"]
            if classification and classification["mode"] == "affectionate" and classification["confidence"] == "high":
                state.closeness = min(3, state.closeness + 1)
            await self._save_state()

    def observe_assistant_reply(self, text: str) -> None:
        """助手回复里出现了“主人”→ 进入称呼冷却（用户听到了，接下来别再叫）。"""
        if not text.strip():
            return
        state = self.state
        if "主人" in text:
            state.nickname_cooldown_turns = 3

    def hint_line(self) -> str:
        mode = MODES.get(self.state.mode, MODES["calm"])
        cooldown = " 刚用过“主人”，本轮别再叫。" if self.state.nickname_cooldown_turns > 0 else ""
        return (
            f"（本回合基调：{mode['label']}；亲密度 {self.state.closeness}/3。"
            f"{mode['guidance']}{cooldown}）"
        )


class RelationshipProcessor(FrameProcessor):
    """把本轮关系 hint 追加到最新用户消息尾部，再交给 LLM（两种引擎通用）。"""

    def __init__(self, *, brain: RelationshipBrain, **kwargs: Any):
        super().__init__(**kwargs)
        self._brain = brain

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            frame = self._with_hint(frame)
        await self.push_frame(frame, direction)

    def _with_hint(self, frame: LLMContextFrame) -> LLMContextFrame:
        import copy

        messages = list(frame.context.messages)
        last_user_idx = None
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break
        if last_user_idx is None:
            return frame
        user_msg = dict(messages[last_user_idx])
        content = str(user_msg.get("content") or "")
        hint = self._brain.hint_line()
        if not content.strip():
            content = hint
        elif not content.endswith(hint):
            content = f"{content}\n{hint}"
        user_msg["content"] = content
        messages[last_user_idx] = user_msg
        context = copy.copy(frame.context)
        context._messages = messages
        return LLMContextFrame(context=context, speculation=frame.speculation)
