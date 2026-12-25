"""AIBaseClient：本地 ai-base CLI（vendored 语音扩展版）的 asyncio 子进程封装。

协议（JSONL，见 aibase/src/cli/main.cpp 的 jsonl_mode 扩展）：
- 请求：{"type":"prompt","text"} / {"type":"cancel"} /
        {"type":"truncate_last_assistant","text"} / {"type":"new"}
- 事件：session / content_delta{text} / cli_run_start{index} /
        cli_run_end{status,answer,...} / cli_truncate_end{ok,error}

设计要点（对齐 pi-weixin-gateway/src/rpc.ts 的 PiRpc 模式）：
- 一个 bot 进程生命周期内**长驻一个子进程**，会话 id 固定 → ai-base 自己把
  JSONL 历史落盘到 --data-dir/sessions/<id>.json，WS 重连后新进程用同一个
  session id 启动即恢复全部上下文（解决“每次重连失忆”）；
- in-band cancel：运行中发 {"type":"cancel"} → 子进程取消本次生成、保留已
  念出部分并继续存活（SIGINT 会杀进程，语音场景不能用）；
- truncate_last_assistant：barge-in 后把最后一条 assistant 消息改成“实际念出
  的文本”（空串 = 删除），由子进程持锁原子完成，Python 侧不改文件；
- 子进程意外死亡 → 下一次 prompt 自动重启，session id 不变，历史从磁盘恢复。

语音流水线是单轮串行的：同一时刻只有一个活跃 run，事件路由不需要 index 匹配。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

DEFAULT_BINARY = str(Path(__file__).resolve().parent.parent / "aibase" / "bin" / "ai-base")


@dataclass
class AIBaseRun:
    """一次 prompt 的流式结果。deltas() 消费 content_delta，done 在 cli_run_end 置位。"""

    done: asyncio.Event = field(default_factory=asyncio.Event)
    status: str = "running"
    answer: str = ""
    _queue: asyncio.Queue[str] = field(default_factory=asyncio.Queue)

    async def deltas(self):
        while True:
            try:
                yield self._queue.get_nowait()
            except asyncio.QueueEmpty:
                if self.done.is_set():
                    return
                await asyncio.sleep(0.01)


@dataclass
class AIBaseClientConfig:
    base_url: str
    model: str
    data_dir: Path
    session_id: str = "xiaoyu"
    cwd: str | None = None
    temperature: float = 0.65
    top_p: float = 0.9
    binary: str = DEFAULT_BINARY
    system_prompt_file: Path | None = None
    extra_body: dict[str, Any] | None = None


class AIBaseClient:
    def __init__(self, config: AIBaseClientConfig) -> None:
        self._config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._run: AIBaseRun | None = None
        self._truncate_ack: asyncio.Event | None = None
        self._ready: asyncio.Event | None = None
        self._stdin_lock = asyncio.Lock()

    @property
    def session_id(self) -> str:
        return self._config.session_id

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        """启动子进程并等首个 session 事件（就绪）。"""
        if self._alive():
            return
        cfg = self._config
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            cfg.binary,
            "--jsonl",
            "--base-url", cfg.base_url,
            "--model", cfg.model,
            "--data-dir", str(cfg.data_dir),
            "--session", cfg.session_id,
            "--temperature", f"{cfg.temperature:g}",
            "--top-p", f"{cfg.top_p:g}",
        ]
        if cfg.cwd:
            cmd += ["--cwd", cfg.cwd]
        if cfg.system_prompt_file is not None:
            cmd += ["--system", str(cfg.system_prompt_file)]
        if cfg.extra_body:
            cmd += ["--extra-body", json.dumps(cfg.extra_body, ensure_ascii=False)]
        logger.info(f"aibase client starting: {cfg.binary} --session {cfg.session_id}")
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._ready = asyncio.Event()
        self._reader_task = asyncio.create_task(self._read_loop(), name="aibase-reader")
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.error("aibase client did not become ready (no session event)")
            await self.close()
            raise

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text:
                    continue
                try:
                    event = json.loads(text)
                except json.JSONDecodeError:
                    logger.debug(f"aibase non-json output: {text[:200]}")
                    continue
                await self._dispatch(event)
        finally:
            returncode = None
            if self._proc is not None:
                returncode = await self._proc.wait()
            logger.warning(f"aibase process exited (code={returncode})")
            if self._ready is not None and not self._ready.is_set():
                self._ready.set()  # 让 start() 的等待能醒来去报错
            if self._run is not None:
                self._run.status = f"error:process-exited:{returncode}"
                self._run.answer = ""
                self._run.done.set()

    async def _dispatch(self, event: dict[str, Any]) -> None:
        etype = str(event.get("type") or "")
        if etype == "session":
            if self._ready is not None:
                self._ready.set()
        elif etype == "content_delta" and self._run is not None:
            text = str(event.get("text") or "")
            if text:
                self._run.answer += text
                self._run._queue.put_nowait(text)
        elif etype == "cli_run_end" and self._run is not None:
            self._run.status = str(event.get("status") or "completed")
            answer = event.get("answer")
            if isinstance(answer, str) and answer:
                self._run.answer = answer
            self._run.done.set()
        elif etype == "cli_truncate_end":
            if not event.get("ok"):
                logger.warning(f"aibase truncate failed: {event.get('error')}")
            if self._truncate_ack is not None:
                self._truncate_ack.set()

    async def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._stdin_lock:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()

    async def prompt(self, text: str) -> AIBaseRun:
        """发起一次生成。子进程不在/已死时自动重启（session 从磁盘恢复）。"""
        if not self._alive():
            await self.start()
        run = AIBaseRun()
        self._run = run
        try:
            await self._send({"type": "prompt", "text": text})
        except (ConnectionResetError, BrokenPipeError) as exc:
            self._run = None
            raise RuntimeError(f"aibase prompt failed to send: {exc}") from exc
        return run

    async def cancel(self) -> None:
        """取消当前生成并等它落定（in-band，进程不死）。无活跃 run 时直接返回。"""
        if self._run is None or self._run.done.is_set():
            return
        try:
            await self._send({"type": "cancel"})
        except (ConnectionResetError, BrokenPipeError):
            return
        try:
            await asyncio.wait_for(self._run.done.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            logger.warning("aibase cancel did not settle in 10s")

    async def truncate_last_assistant(self, spoken: str) -> bool:
        """把最后一条 assistant 消息截断成已念出的文本（空串 = 删除）。"""
        if not self._alive():
            return False
        ack = asyncio.Event()
        self._truncate_ack = ack
        try:
            await self._send({"type": "truncate_last_assistant", "text": spoken})
            await asyncio.wait_for(ack.wait(), timeout=10.0)
            return True
        except (asyncio.TimeoutError, ConnectionResetError, BrokenPipeError) as exc:
            logger.warning(f"aibase truncate request failed: {exc}")
            return False

    async def reset(self) -> None:
        """清空会话（对应旧协议 clear）。历史从下一条 prompt 重新开始。"""
        if self._run is not None and not self._run.done.is_set():
            await self.cancel()
        if not self._alive():
            return
        try:
            await self._send({"type": "new"})
        except (ConnectionResetError, BrokenPipeError):
            pass

    async def close(self) -> None:
        proc, reader = self._proc, self._reader_task
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
            except (asyncio.TimeoutError, ConnectionResetError):
                proc.kill()
                await proc.wait()
        if reader is not None and not reader.done():
            reader.cancel()
            try:
                await reader
            except BaseException:
                pass
        self._proc = None
        self._reader_task = None
