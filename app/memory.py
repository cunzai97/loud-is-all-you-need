from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from pathlib import Path


def _grams(text: str) -> set[str]:
    clean = re.sub(r"[^\w\u3400-\u9fff]+", "", text.lower())
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


# 助手这些回答会把模型带向“我是 AI / 客服道歉”的腔调，
# 一旦当天被召回就形成自我强化循环（越聊越像机器），直接不参与召回。
_POISON_PATTERNS = (
    "ai助手",
    "ai 助手",
    "我是ai",
    "我是 ai",
    "作为ai",
    "作为 ai",
    "人工智能",
    "语言模型",
    "抱歉让您有",
    "抱歉让你有",
    "我会努力改进",
    "我会努力更",
    "小机器",
    "台机器",
    "我是机器人",
    "我是个机器",
)


def _is_noise(user_text: str, assistant_text: str) -> bool:
    """短寒暄和“承认自己是机器+道歉”的陈旧回答不值得当参考资料。"""
    if len((user_text or "").strip()) < 5:
        return True
    low = (assistant_text or "").lower()
    return any(pattern in low for pattern in _POISON_PATTERNS)


class MemoryStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_text TEXT NOT NULL,
                assistant_text TEXT NOT NULL,
                created_at REAL NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add_turn(self, session_id: str, user_text: str, assistant_text: str) -> None:
        if not user_text.strip() or not assistant_text.strip():
            return
        with self.lock, self._connect() as db:
            db.execute(
                "INSERT INTO turns(session_id,user_text,assistant_text,created_at) VALUES(?,?,?,?)",
                (session_id, user_text.strip(), assistant_text.strip(), time.time()),
            )

    def recall(self, query: str, limit: int = 4) -> list[dict]:
        query_grams = _grams(query)
        if not query_grams:
            return []
        with self.lock, self._connect() as db:
            rows = db.execute(
                "SELECT id,user_text,assistant_text,created_at FROM turns ORDER BY id DESC LIMIT 500"
            ).fetchall()
        now = time.time()
        scored = []
        for row_id, user_text, assistant_text, created_at in rows:
            if _is_noise(user_text, assistant_text):
                continue
            candidate = _grams(user_text + assistant_text)
            overlap = len(query_grams & candidate)
            if not overlap:
                continue
            lexical = overlap / math.sqrt(max(1, len(query_grams) * len(candidate)))
            recency = 1 / (1 + max(0, now - created_at) / 2_592_000)
            scored.append((lexical + recency * 0.08, row_id, user_text, assistant_text, created_at))
        scored.sort(reverse=True)
        return [
            {"id": row_id, "user": user, "assistant": assistant, "created_at": created}
            for _, row_id, user, assistant, created in scored[: max(0, min(limit, 10))]
        ]

    def recent(self, limit: int = 50) -> list[dict]:
        with self.lock, self._connect() as db:
            rows = db.execute(
                "SELECT id,user_text,assistant_text,created_at FROM turns ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [{"id": r[0], "user": r[1], "assistant": r[2], "created_at": r[3]} for r in rows]

    def clear(self) -> None:
        with self.lock, self._connect() as db:
            db.execute("DELETE FROM turns")

    def count(self) -> int:
        with self.lock, self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0])

    @staticmethod
    def prompt(items: list[dict]) -> str:
        if not items:
            return ""
        lines = [
            "以下是本机长期记忆里可能相关的过往聊天，只当背景参考资料：",
            "- 不要照搬里面的句子、语气或说法，尤其别重复你上次说过的话；",
            "- 只在确实相关时用，不确定就不要提，也不要声称记得没发生的事；",
            "- 不要把对话拉回这些旧话题。",
        ]
        for item in reversed(items):
            lines.append(f"用户曾说：{item['user']}")
            lines.append(f"你曾答：{item['assistant']}")
        return "\n".join(lines)

