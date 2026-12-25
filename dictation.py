from __future__ import annotations

import argparse
import uuid
import hashlib
from dictation_devices import candidates, free_mib, worker_environment
import ctypes
import fcntl
import json
import math
import os
import queue
import select
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from dictation_polish import (
    DEFAULT_PREFS_PATH,
    LLMPolisher,
    PrefsStore,
    append_history,
    apply_correction_rules,
    normalize_dictation,
    select_terms,
    safe_polish,
    echoes_terms,
    build_asr_context,
)

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = Path("/media/pan/未来/LLM/qwen/Qwen3-ASR-1.7B-hf")
SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * 2 * FRAME_MS // 1000
SILENCE_SEGMENT_MS = 1_200
MAX_SEGMENT_SECONDS = 25.0


# XInitThreads must run before GTK opens its display connection.
X11 = ctypes.CDLL("libX11.so.6")
XTEST = ctypes.CDLL("libXtst.so.6")
X11.XInitThreads()

X11.XOpenDisplay.argtypes = [ctypes.c_char_p]
X11.XOpenDisplay.restype = ctypes.c_void_p
X11.XCloseDisplay.argtypes = [ctypes.c_void_p]
X11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
X11.XDefaultRootWindow.restype = ctypes.c_ulong
X11.XStringToKeysym.argtypes = [ctypes.c_char_p]
X11.XStringToKeysym.restype = ctypes.c_ulong
X11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
X11.XKeysymToKeycode.restype = ctypes.c_ubyte
X11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
X11.XInternAtom.restype = ctypes.c_ulong
X11.XGetWindowProperty.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_ulong,
    ctypes.c_long,
    ctypes.c_long,
    ctypes.c_int,
    ctypes.c_ulong,
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte)),
]
X11.XGetWindowProperty.restype = ctypes.c_int
X11.XFree.argtypes = [ctypes.c_void_p]
X11.XSendEvent.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.c_int,
    ctypes.c_long,
    ctypes.c_void_p,
]
X11.XSendEvent.restype = ctypes.c_int
X11.XFlush.argtypes = [ctypes.c_void_p]
X11.XGetInputFocus.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_int),
]
X11.XGrabKey.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_uint,
    ctypes.c_ulong,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
]
X11.XUngrabKey.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_ulong]
X11.XNextEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
X11.XkbSetDetectableAutoRepeat.argtypes = [
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
]
X11.XkbSetDetectableAutoRepeat.restype = ctypes.c_int
X11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte)]
X11.XQueryKeymap.restype = ctypes.c_int
X11.XQueryPointer.argtypes = [
    ctypes.c_void_p,
    ctypes.c_ulong,
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_ulong),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_uint),
]
X11.XQueryPointer.restype = ctypes.c_int
XTEST.XTestFakeKeyEvent.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_int,
    ctypes.c_ulong,
]
XTEST.XTestFakeKeyEvent.restype = ctypes.c_int


import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402


class XKeyEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("root", ctypes.c_ulong),
        ("subwindow", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("x_root", ctypes.c_int),
        ("y_root", ctypes.c_int),
        ("state", ctypes.c_uint),
        ("keycode", ctypes.c_uint),
        ("same_screen", ctypes.c_int),
    ]


class XEvent(ctypes.Union):
    _fields_ = [("type", ctypes.c_int), ("xkey", XKeyEvent), ("padding", ctypes.c_long * 24)]


class SingleInstance:
    def __init__(self) -> None:
        runtime_dir = Path(os.getenv("XDG_RUNTIME_DIR", "/tmp"))
        runtime_dir.mkdir(parents=True, exist_ok=True)
        self.path = runtime_dir / f"local-voice-dictation-{os.getuid()}.lock"
        self.file = self.path.open("w", encoding="utf-8")

    def acquire(self) -> None:
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("语音输入悬浮球已经在运行") from exc
        self.file.write(str(os.getpid()))
        self.file.flush()


class X11Controller:
    CURRENT_TIME = 0
    SUBSTRUCTURE_NOTIFY_MASK = 1 << 19
    SUBSTRUCTURE_REDIRECT_MASK = 1 << 20

    def __init__(self) -> None:
        self.display = X11.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("无法连接 X11；当前版本需要 X11 桌面会话")

    def close(self) -> None:
        if self.display:
            X11.XCloseDisplay(self.display)
            self.display = None

    def active_window(self) -> int | None:
        """Return the EWMH top-level window, avoiding IBus focus proxy windows."""
        root = X11.XDefaultRootWindow(self.display)
        atom = X11.XInternAtom(self.display, b"_NET_ACTIVE_WINDOW", False)
        actual_type = ctypes.c_ulong()
        actual_format = ctypes.c_int()
        item_count = ctypes.c_ulong()
        remaining = ctypes.c_ulong()
        value = ctypes.POINTER(ctypes.c_ubyte)()
        status = X11.XGetWindowProperty(
            self.display,
            root,
            atom,
            0,
            1,
            False,
            0,
            ctypes.byref(actual_type),
            ctypes.byref(actual_format),
            ctypes.byref(item_count),
            ctypes.byref(remaining),
            ctypes.byref(value),
        )
        if status != 0 or not value or item_count.value < 1:
            return None
        try:
            window = int(ctypes.cast(value, ctypes.POINTER(ctypes.c_ulong))[0])
            return window if window > 1 else None
        finally:
            X11.XFree(value)

    def window_class(self, window: int | None) -> str:
        """Return WM_CLASS for window-aware LLM polishing (best-effort)."""
        if not window:
            return ""
        try:
            proc = subprocess.run(
                ["xprop", "-id", hex(window), "WM_CLASS"],
                capture_output=True,
                text=True,
                timeout=0.4,
            )
            if proc.returncode != 0:
                return ""
            parts = proc.stdout.split("=", 1)[-1].replace('"', "").strip()
            return parts[:80]
        except Exception:
            return ""

    def _keycode(self, name: bytes) -> int:
        keysym = X11.XStringToKeysym(name)
        return int(X11.XKeysymToKeycode(self.display, keysym))

    def focus(self):
        window, mode = ctypes.c_ulong(), ctypes.c_int()
        X11.XGetInputFocus(self.display, ctypes.byref(window), ctypes.byref(mode))
        return window.value

    def title(self, window):
        if not window:
            return ""
        try:
            return subprocess.check_output(
                ["xprop", "-id", hex(window), "_NET_WM_NAME"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=0.25,
            )[:512]
        except (OSError, UnicodeError, subprocess.SubprocessError):
            return ""

    def paste(self, target: int | None) -> bool:
        if not target or self.active_window() != target:
            return False
        # Shift+Insert is the common X11 text-paste binding shared by GTK, Qt,
        # browsers and terminal emulators. Ctrl+V is intentionally avoided:
        # terminals use it for quoted input and web terminals may interpret it
        # as an image-paste request.
        shift = self._keycode(b"Shift_L")
        insert = self._keycode(b"Insert")
        if not shift or not insert:
            return False
        sent = [
            XTEST.XTestFakeKeyEvent(self.display, key, down, 0)
            for key, down in ((shift, True), (insert, True), (insert, False), (shift, False))
        ]
        X11.XFlush(self.display)
        return all(sent)


@dataclass
class Session:
    target: int | None
    cancelled: threading.Event = field(default_factory=threading.Event)
    edited: threading.Event = field(default_factory=threading.Event)
    watch_stop: threading.Event = field(default_factory=threading.Event)
    context: str = ""
    title: str = ""
    focus: int = 0
    draft: str = ""


def _watch_user_input(cancel_event: threading.Event, stop_event: threading.Event) -> None:
    """Detect intervening input while waiting for the final transcript."""
    display = X11.XOpenDisplay(None)
    if not display:
        return
    try:
        root = X11.XDefaultRootWindow(display)
        # Ignore our own paste keys, including modifier releases from the stop chord.
        ignore = [
            X11.XKeysymToKeycode(display, X11.XStringToKeysym(k))
            for k in (b"Shift_L", b"Insert", b"Control_L", b"Alt_L")
        ]
        baseline = (ctypes.c_ubyte * 32)()
        X11.XQueryKeymap(display, baseline)
        for key in ignore:
            baseline[key >> 3] |= 1 << (key & 7)
        baseline_bytes = bytes(baseline)
        current = (ctypes.c_ubyte * 32)()
        ret_root = ctypes.c_ulong()
        ret_child = ctypes.c_ulong()
        root_x = ctypes.c_int()
        root_y = ctypes.c_int()
        win_x = ctypes.c_int()
        win_y = ctypes.c_int()
        mask = ctypes.c_uint()
        while not stop_event.is_set() and not cancel_event.is_set():
            X11.XQueryKeymap(display, current)
            for key in ignore:
                current[key >> 3] |= 1 << (key & 7)
            cur_bytes = bytes(current)
            # Trigger on any newly pressed key compared to baseline.
            if any((c & ~b) for c, b in zip(cur_bytes, baseline_bytes)):
                cancel_event.set()
                return
            # Update baseline as previously held keys are released.
            baseline_bytes = bytes((b & c) for b, c in zip(baseline_bytes, cur_bytes))
            X11.XQueryPointer(
                display,
                root,
                ctypes.byref(ret_root),
                ctypes.byref(ret_child),
                ctypes.byref(root_x),
                ctypes.byref(root_y),
                ctypes.byref(win_x),
                ctypes.byref(win_y),
                ctypes.byref(mask),
            )
            # Button1Mask..Button5Mask (bits 8..12)
            if mask.value & 0x1F00:
                cancel_event.set()
                return
            stop_event.wait(0.025)
    finally:
        X11.XCloseDisplay(display)


class HotkeyListener:
    """Toggle hotkey via XQueryKeymap polling so keys are never grabbed from apps."""

    MODIFIER_ALIASES = {
        "ctrl": [b"Control_L", b"Control_R"],
        "control": [b"Control_L", b"Control_R"],
        "alt": [b"Alt_L", b"Alt_R"],
        "shift": [b"Shift_L", b"Shift_R"],
        "super": [b"Super_L", b"Super_R"],
    }

    def __init__(self, callback: Callable[[], None], spec: str = "ctrl+alt", cancel=None) -> None:
        self.callback = callback
        self.spec = spec
        self.cancel = cancel
        self.thread: threading.Thread | None = None
        self.running = threading.Event()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name="dictation-hotkey", daemon=True)
        self.thread.start()

    def _key_groups(self, display: int) -> list[list[int]]:
        groups = []
        for part in self.spec.lower().split("+"):
            part = part.strip()
            if not part:
                continue
            names = self.MODIFIER_ALIASES.get(part, [part.encode("utf-8")])
            codes = []
            for name in names:
                code = int(X11.XKeysymToKeycode(display, X11.XStringToKeysym(name)))
                if code:
                    codes.append(code)
            if codes:
                groups.append(codes)
        return groups

    def _run(self) -> None:
        display = X11.XOpenDisplay(None)
        if not display:
            return
        groups = self._key_groups(display)
        if not groups:
            X11.XCloseDisplay(display)
            return
        keys = (ctypes.c_ubyte * 32)()
        held = False
        escaped = False
        esc = X11.XKeysymToKeycode(display, X11.XStringToKeysym(b"Escape"))

        def down(codes: list[int]) -> bool:
            return any((keys[c >> 3] >> (c & 7)) & 1 for c in codes)

        self.running.set()
        try:
            while True:
                X11.XQueryKeymap(display, keys)
                if self.cancel and esc:
                    if down([esc]) and not escaped:
                        GLib.idle_add(self.cancel)
                    escaped = down([esc])
                if not held and all(down(g) for g in groups):
                    held = True
                    GLib.idle_add(self.callback)
                elif held and not any(down(g) for g in groups):
                    held = False
                time.sleep(0.02)
        finally:
            X11.XCloseDisplay(display)


class SpeechSegmenter:
    """Cut continuous speech into segments on long silence or max duration."""

    def __init__(
        self, silence_ms: int = SILENCE_SEGMENT_MS, max_seconds: float = MAX_SEGMENT_SECONDS
    ) -> None:
        self.silence_limit_ms = silence_ms
        self.max_bytes = int(max_seconds * SAMPLE_RATE * 2)
        self.min_bytes = int(0.15 * SAMPLE_RATE * 2)
        self.pre_roll: deque[bytes] = deque(maxlen=40)
        self.pre_roll_voice: deque[bool] = deque(maxlen=40)
        self.recent: deque[bool] = deque(maxlen=5)
        self.reset()

    def reset(self) -> None:
        self.frames = bytearray()
        self.in_voice = False
        self.silence_ms = 0
        self.pre_roll.clear()
        self.pre_roll_voice.clear()
        self.recent.clear()

    def feed(self, chunk: bytes, voice: bool) -> bytes | None:
        self.pre_roll.append(chunk)
        self.pre_roll_voice.append(voice)
        if not self.in_voice:
            self.recent.append(voice)
            if sum(self.recent) >= 3:
                self.in_voice = True
                self.silence_ms = 0
                self.frames = bytearray(b"".join(self.pre_roll))
            return None
        self.frames.extend(chunk)
        self.silence_ms = 0 if voice else self.silence_ms + FRAME_MS
        if self.silence_ms >= self.silence_limit_ms or len(self.frames) >= self.max_bytes:
            pcm = self._emit(trim_keep_ms=240)
            # Never feed an already committed frame into the next segment.
            self.reset()
            return pcm
        return None

    def _emit(self, trim_keep_ms: int = 0, final: bool = False) -> bytes:
        if self.in_voice and (len(self.frames) >= self.min_bytes or final):
            pcm = bytes(self.frames)
            if self.silence_ms > trim_keep_ms:
                trim = min(
                    len(pcm) // 2 * 2, int((self.silence_ms - trim_keep_ms) / 1000 * SAMPLE_RATE * 2)
                )
                pcm = pcm[: len(pcm) - trim]
            return pcm
        min_voice = 3
        if not self.in_voice and sum(self.pre_roll_voice) >= min_voice:
            voices = list(self.pre_roll_voice)
            first_voice = next((i for i, v in enumerate(voices) if v), None)
            preroll_frames = list(self.pre_roll)
            start = max(0, (first_voice or 0) - 12)
            preroll = b"".join(preroll_frames[start:])
            if len(preroll) >= self.min_bytes:
                return preroll
        return b""

    def flush(self, final: bool = False) -> bytes:
        pcm = self._emit(trim_keep_ms=320, final=final)
        self.reset()
        return pcm


class AudioRecorder:
    RING_FRAMES = 75
    SEED_FRAMES = 40

    def __init__(self, out_queue: queue.Queue, silence_ms: int = SILENCE_SEGMENT_MS) -> None:
        self.silence_ms = silence_ms
        self.out_queue = out_queue
        self.target_window: Session | None = None
        self.cut_id = 0
        self.process: subprocess.Popen[bytes] | None = None
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.segmenter = SpeechSegmenter(silence_ms=silence_ms)
        self.level = 0.0
        self.voice_started = False
        self._lock = threading.RLock()
        self._ring: deque[tuple[int, bytes, bool]] = deque(maxlen=self.RING_FRAMES)
        self._seq = 0
        self._session_end_seq = 0
        self._capturing = False
        self._closed = False

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def ensure_running(self) -> None:
        with self._lock:
            if self._closed or self.running:
                return
            command = [
                "parec",
                "--raw",
                f"--rate={SAMPLE_RATE}",
                "--format=s16le",
                "--channels=1",
                "--latency-msec=40",
            ]
            self.process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            stream_stop = threading.Event()
            self.stop_event = stream_stop
            self.thread = threading.Thread(
                target=self._read,
                args=(self.process, stream_stop),
                name="dictation-recorder",
                daemon=True,
            )
            self.thread.start()
            print("[dictation] 常驻麦克风预收音已启动（仅内存保留最近 1.5 秒）", flush=True)

    def start(self, target_window: Session | None = None) -> None:
        with self._lock:
            if self._capturing:
                return
            self.ensure_running()
            if not self.running:
                raise RuntimeError("parec 未能启动")
            self.target_window = target_window
            self.segmenter.reset()
            seed = [(chunk, voice) for seq, chunk, voice in self._ring if seq > self._session_end_seq]
            for chunk, voice in seed[-self.SEED_FRAMES :]:
                self.segmenter.pre_roll.append(chunk)
                self.segmenter.pre_roll_voice.append(False)
            self.voice_started = False
            self._capturing = True

    def _read(self, process: subprocess.Popen[bytes], stop_event: threading.Event) -> None:
        try:
            import webrtcvad

            vad = webrtcvad.Vad(2)
        except ImportError:
            vad = None
        noise_rms = 0.003
        stdout = process.stdout
        if stdout is None:
            return
        fd = stdout.fileno()
        buf = bytearray()
        while not stop_event.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.5)
            except OSError:
                break
            if not ready:
                continue
            try:
                data = os.read(fd, FRAME_BYTES * 4)
            except OSError:
                break
            if not data:
                break
            buf.extend(data)
            while len(buf) >= FRAME_BYTES:
                chunk = bytes(buf[:FRAME_BYTES])
                del buf[:FRAME_BYTES]
                samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
                vad_voice = bool(vad and vad.is_speech(chunk, SAMPLE_RATE))
                energetic = rms >= max(0.0045, noise_rms * 1.8)
                voice = (
                    (vad_voice and energetic or rms >= max(0.016, noise_rms * 2.6)) if vad else energetic
                )
                if not voice:
                    noise_rms = noise_rms * 0.985 + min(rms, 0.015) * 0.015
                self._handle_frame(chunk, voice, min(1.0, rms / 0.11))
        with self._lock:
            if self.process is process and not self._closed:
                print("[dictation] 警告：常驻麦克风流意外断开，下次按键时将自动重建", flush=True)

    def _handle_frame(self, chunk: bytes, voice: bool, level: float) -> None:
        with self._lock:
            self.level = level
            self._seq += 1
            self._ring.append((self._seq, chunk, voice))
            if self._capturing and not self._closed:
                segment = self.segmenter.feed(chunk, voice)
                if segment:
                    self.voice_started = True
                    self.cut_id += 1
                    self.out_queue.put((segment, self.target_window))

    def preview(self):
        with self._lock:
            if self._capturing and self.segmenter.in_voice and self.segmenter.silence_ms < 300:
                return self.cut_id, bytes(self.segmenter.frames)
        return self.cut_id, b""

    def stop_session(self, discard: bool = False) -> None:
        with self._lock:
            self._session_end_seq = self._seq
            if not self._capturing:
                self.segmenter.reset()
                return
            self._capturing = False
            tail = b"" if discard else self.segmenter.flush(final=True)
            self.segmenter.reset()
            self.cut_id += 1
            if tail:
                self.out_queue.put((tail, self.target_window))

    def stop(self, discard: bool = False) -> None:
        self.stop_session(discard=discard)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._capturing = False
            self._session_end_seq = self._seq
            self.segmenter.reset()
            self.stop_event.set()
            process = self.process
            thread = self.thread
            self.process = None
            self.thread = None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        if process and process.stdout:
            process.stdout.close()
        with self._lock:
            self.level = 0.0


class ASRClient:
    def __init__(self, model_path: Path, port: int, device: str = "auto") -> None:
        self.model_path = model_path.expanduser().resolve()
        self.port = port
        self._preferred_device = device
        self.instance = uuid.uuid4().hex
        self._closed = False
        self._failed: set[str] = set()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.device = device
        self.base_url = f"http://127.0.0.1:{port}"
        self.process: subprocess.Popen[bytes] | None = None
        self.log_file = None

    def _request(
        self,
        method: str,
        route: str,
        body: bytes | None = None,
        content_type: str | None = None,
        timeout: float = 5,
        extra_headers: dict[str, str] | None = None,
    ) -> dict:
        headers = {"Content-Type": content_type} if content_type else {}
        if extra_headers:
            headers.update(extra_headers)
        request = urllib.request.Request(
            f"{self.base_url}{route}", data=body, headers=headers, method=method
        )
        try:
            with self._opener.open(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            try:
                detail = str(json.loads(detail).get("detail", detail))
            except json.JSONDecodeError:
                pass
            raise RuntimeError(detail) from exc

    def health(self, timeout: float = 1) -> dict | None:
        try:
            return self._request("GET", "/health", timeout=timeout)
        except (OSError, RuntimeError, urllib.error.URLError, json.JSONDecodeError):
            return None

    def _start_worker(self) -> None:
        if not self.model_path.is_dir():
            raise RuntimeError(f"找不到 ASR 模型：{self.model_path}")
        logs = ROOT_DIR / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self.log_file = (logs / "dictation-asr.log").open("ab", buffering=0)
        environment = worker_environment(self.device, self.model_path, self.port, self.instance)
        python = ROOT_DIR / ".venv-asr-hf" / "bin" / "python"
        if not python.is_file():
            raise RuntimeError("缺少 .venv-asr-hf，请先安装项目的 ASR 运行环境")
        if self._closed:
            raise RuntimeError("听写已退出")
        self.process = subprocess.Popen(
            [
                str(python),
                "-m",
                "uvicorn",
                "workers.asr_hf:app",
                "--app-dir",
                str(ROOT_DIR),
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=ROOT_DIR,
            env=environment,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def _owned(self, info):
        return bool(
            self.process
            and self.process.poll() is None
            and info
            and info.get("instance") == self.instance
            and info.get("pid") == self.process.pid
        )

    def _matches(self, info):
        return (
            self._owned(info)
            and info.get("loaded")
            and info.get("backend") == self.device
            and info.get("model") == str(self.model_path)
        )

    def ensure_ready(self, *, new_session=False) -> dict:
        if self._closed:
            raise RuntimeError("听写已退出")
        if new_session:
            self._failed.clear()
        health = self.health() if self.process else None
        resident = self.device if self._matches(health) else None
        if resident and not new_session:
            return health
        free = free_mib() if self._preferred_device == "auto" else {}
        options = candidates(self._preferred_device, free, resident)
        print(f"[dictation] 可用 MiB {free}，候选 {options}", flush=True)
        for device in options:
            if self._closed:
                break
            if device in self._failed and device != "cpu":
                continue
            if device == resident and self._matches(health):
                return health
            self.shutdown()
            self.device = device
            try:
                self._start_worker()
                limit = time.monotonic() + 45
                while time.monotonic() < limit and not self._closed:
                    if self.process is None or self.process.poll() is not None:
                        raise RuntimeError("ASR 启动失败，请检查端口和日志")
                    health = self.health()
                    if health:
                        if not self._owned(health):
                            raise RuntimeError(f"端口 {self.port} 已被其他服务使用，拒绝接管")
                        break
                    time.sleep(0.15)
                else:
                    raise RuntimeError("ASR 启动超时或取消")
                if health.get("backend") != device:
                    raise RuntimeError(f"后端不匹配 {health.get('backend')}")
                if (
                    self._preferred_device == "auto"
                    and device != "cpu"
                    and device not in candidates("auto", free_mib())
                ):
                    raise RuntimeError("加载前显存余量发生变化")
                loaded = self._load("cpu" if device == "cpu" else "cuda")
                if not self._matches(loaded):
                    raise RuntimeError("模型或设备校验失败")
                print(
                    f"[dictation] ASR READY {device} {loaded.get('gpu_name', '')} pid={loaded['pid']}",
                    flush=True,
                )
                return loaded
            except Exception as exc:
                self.shutdown()
                self._failed.add(device)
                if device == "cpu" or "拒绝接管" in str(exc):
                    raise
                print(f"[dictation] {device} 不可用，尝试下一设备：{exc}", flush=True)
        raise RuntimeError("听写服务已关闭")

    def _load(self, device: str) -> dict:
        payload = json.dumps(
            {"model_dir": str(self.model_path), "device": device}, ensure_ascii=False
        ).encode("utf-8")
        return self._request("POST", "/load", payload, "application/json", timeout=600)

    def transcribe(self, pcm16: bytes, context_text: str = "") -> str:
        while True:
            self.ensure_ready()
            try:
                return self._decode(pcm16, context_text)
            except (RuntimeError, OSError) as exc:
                if self.device == "cpu" or self._closed:
                    raise
                self._failed.add(self.device)
                print(f"[dictation] {self.device} 转写异常，保留音频重试：{exc}", flush=True)
                self.shutdown()

    def _decode(self, pcm16: bytes, context_text: str, preview=False) -> str:
        audio = np.frombuffer(pcm16, dtype="<i2").astype("<f4") / 32768.0
        extra = {"X-ASR-Preview": "1"} if preview else {}
        if context_text:
            extra["X-ASR-Context"] = urllib.parse.quote(context_text[-380:])
        result = self._request(
            "POST",
            "/transcribe",
            audio.astype("<f4", copy=False).tobytes(),
            "application/octet-stream",
            timeout=180,
            extra_headers=extra,
        )
        return str(result.get("text", "")).strip()

    def shutdown(self) -> None:
        process, self.process = self.process, None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        if self.log_file:
            self.log_file.close()
            self.log_file = None
        self.device = self._preferred_device

    def close(self):
        self._closed = True
        self.shutdown()


class Bubble(Gtk.Window):
    SIZE = 88

    COLORS = {
        "idle": (0.20, 0.85, 0.76),
        "warming": (0.95, 0.72, 0.28),
        "listening": (1.0, 0.38, 0.30),
        "processing": (0.42, 0.70, 1.0),
        "success": (0.40, 0.92, 0.55),
        "error": (1.0, 0.30, 0.38),
    }

    TOOLTIPS = {
        "idle": "语音输入已就绪 · 按 Ctrl+Alt 或点一下悬浮球开始说话",
        "warming": "正在将 ASR 加载到显卡…",
        "listening": "正在聆听 · 停顿自动成段输入 · 再按 Ctrl+Alt 结束 · Esc 取消",
        "processing": "正在识别剩余片段…",
        "success": "文字已输入",
        "error": "发生错误 · 右键查看",
    }

    def __init__(self, application: "DictationApplication") -> None:
        super().__init__(title="Local Voice Dictation")
        self.controller = application
        self.state = "warming"
        self.phase = 0.0
        self.hovered = False
        self.press_origin: tuple[float, float] | None = None
        self.window_origin: tuple[int, int] | None = None
        self.dragged = False
        self.error_detail = ""
        self.set_default_size(self.SIZE, self.SIZE)
        self.set_resizable(False)
        self.set_decorated(False)
        self.set_keep_above(True)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)
        self.set_accept_focus(False)
        self.set_app_paintable(True)
        self.stick()
        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.set_visual(visual)
        self.area = Gtk.DrawingArea()
        self.area.set_size_request(self.SIZE, self.SIZE)
        self.area.connect("draw", self._draw)
        self.add(self.area)
        self.add_events(
            Gdk.EventMask.BUTTON_PRESS_MASK
            | Gdk.EventMask.BUTTON_RELEASE_MASK
            | Gdk.EventMask.POINTER_MOTION_MASK
            | Gdk.EventMask.ENTER_NOTIFY_MASK
            | Gdk.EventMask.LEAVE_NOTIFY_MASK
        )
        self.connect("button-press-event", self._press)
        self.connect("button-release-event", self._release)
        self.connect("motion-notify-event", self._motion)
        self.connect("enter-notify-event", self._enter)
        self.connect("leave-notify-event", self._leave)
        self.connect("destroy", lambda *_: self.controller.quit())
        GLib.timeout_add(40, self._animate)
        self._place_initially()
        self.set_state("warming")

    def _place_initially(self) -> None:
        display = Gdk.Display.get_default()
        monitor = display.get_primary_monitor() if display else None
        if monitor is None and display:
            monitor = display.get_monitor(0)
        if monitor:
            geometry = monitor.get_workarea()
            self.move(
                geometry.x + geometry.width - self.SIZE - 28,
                geometry.y + geometry.height - self.SIZE - 54,
            )

    def set_state(self, state: str, detail: str = "") -> None:
        self.state = state
        self.error_detail = detail
        tooltip = self.TOOLTIPS.get(state, "")
        if detail:
            tooltip = f"{tooltip}\n{detail}"
        self.set_tooltip_text(tooltip)
        self.area.queue_draw()

    def _animate(self) -> bool:
        self.phase = (self.phase + 0.06) % (math.pi * 2)
        if self.state in {"warming", "listening", "processing", "success"} or self.hovered:
            self.area.queue_draw()
        return True

    def _draw(self, _widget, context) -> bool:
        width = self.SIZE
        center = width / 2
        color = self.COLORS[self.state]
        context.set_operator(1)  # cairo.OPERATOR_SOURCE
        context.set_source_rgba(0, 0, 0, 0)
        context.paint()
        context.set_operator(2)  # cairo.OPERATOR_OVER

        pulse = (math.sin(self.phase * 2) + 1) / 2
        if self.state in {"listening", "processing", "warming"}:
            outer = 33 + pulse * 3
            context.arc(center, center, outer, 0, math.tau)
            context.set_source_rgba(*color, 0.09 + pulse * 0.06)
            context.fill()

        context.arc(center, center + 2, 30, 0, math.tau)
        context.set_source_rgba(0.01, 0.025, 0.035, 0.24)
        context.fill()
        context.arc(center, center, 29, 0, math.tau)
        gradient = __import__("cairo").RadialGradient(center - 8, center - 10, 2, center, center, 33)
        gradient.add_color_stop_rgba(0, 0.10, 0.15, 0.17, 0.98)
        gradient.add_color_stop_rgba(0.72, 0.035, 0.065, 0.075, 0.99)
        gradient.add_color_stop_rgba(1, 0.015, 0.03, 0.035, 1)
        context.set_source(gradient)
        context.fill_preserve()
        context.set_line_width(1.4 if not self.hovered else 2.0)
        context.set_source_rgba(*color, 0.74 if self.hovered else 0.48)
        context.stroke()

        context.set_line_cap(1)  # cairo.LINE_CAP_ROUND
        context.set_line_join(1)
        context.set_source_rgba(*color, 0.96)
        if self.state == "idle":
            context.set_line_width(2.3)
            context.rectangle(center - 5, center - 11, 10, 17)
            context.stroke()
            context.arc(center, center - 2, 10, 0.18, math.pi - 0.18)
            context.stroke()
            context.move_to(center, center + 8)
            context.line_to(center, center + 13)
            context.move_to(center - 5, center + 13)
            context.line_to(center + 5, center + 13)
            context.stroke()
        elif self.state == "listening":
            level = max(0.12, self.controller.recorder.level)
            for index, factor in enumerate((0.45, 0.78, 1.0, 0.72, 0.42)):
                wobble = 0.72 + 0.28 * math.sin(self.phase * 3 + index * 0.9)
                height = 5 + 18 * factor * level * wobble
                x = center + (index - 2) * 6
                context.set_line_width(3.2)
                context.move_to(x, center - height / 2)
                context.line_to(x, center + height / 2)
                context.stroke()
        elif self.state in {"warming", "processing"}:
            context.set_line_width(3.0)
            start = self.phase if self.state == "processing" else -self.phase * 0.65
            context.arc(center, center, 11, start, start + math.pi * 1.35)
            context.stroke()
            dot_x = center + math.cos(start) * 11
            dot_y = center + math.sin(start) * 11
            context.arc(dot_x, dot_y, 2.2, 0, math.tau)
            context.fill()
        elif self.state == "success":
            context.set_line_width(3.2)
            context.move_to(center - 10, center)
            context.line_to(center - 3, center + 7)
            context.line_to(center + 11, center - 8)
            context.stroke()
        else:
            context.set_line_width(3.0)
            context.move_to(center, center - 10)
            context.line_to(center, center + 3)
            context.stroke()
            context.arc(center, center + 10, 1.8, 0, math.tau)
            context.fill()
        return False

    def _press(self, _widget, event) -> bool:
        if event.button == 3:
            self.controller.show_menu(event)
            return True
        if event.button != 1:
            return False
        self.press_origin = (event.x_root, event.y_root)
        self.window_origin = self.get_position()
        self.dragged = False
        return True

    def _motion(self, _widget, event) -> bool:
        if not self.press_origin or not self.window_origin:
            return False
        dx = event.x_root - self.press_origin[0]
        dy = event.y_root - self.press_origin[1]
        if abs(dx) + abs(dy) > 5:
            self.dragged = True
            self.move(int(self.window_origin[0] + dx), int(self.window_origin[1] + dy))
        return True

    def _release(self, _widget, event) -> bool:
        if event.button != 1 or self.press_origin is None:
            return False
        should_toggle = not self.dragged
        self.press_origin = None
        self.window_origin = None
        if should_toggle:
            self.controller.toggle_recording()
        return True

    def _enter(self, *_args) -> bool:
        self.hovered = True
        self.area.queue_draw()
        return False

    def _leave(self, *_args) -> bool:
        self.hovered = False
        self.area.queue_draw()
        return False


class StatusBanner(Gtk.Window):
    """Click-through floating pill near the pointer to show dictation status."""

    def __init__(self, controller: "DictationApplication") -> None:
        super().__init__(title="Dictation Status")
        self.controller = controller
        self.mode = "listening"
        self.count = 0
        self.preview = ""
        self.phase = 0.0
        self._last_pos: tuple[int, int] = (-1000, -1000)
        self.set_decorated(False)
        self.set_resizable(False)
        self.set_keep_above(True)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)
        self.set_accept_focus(False)
        self.set_app_paintable(True)
        self.set_type_hint(Gdk.WindowTypeHint.NOTIFICATION)
        self.stick()
        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self.set_visual(visual)
        self.area = Gtk.DrawingArea()
        self.area.set_size_request(360, 54)
        self.area.connect("draw", self._draw)
        self.add(self.area)
        self.connect("map", self._make_click_through)
        self.hide()
        GLib.timeout_add(50, self._animate)

    def _make_click_through(self, *_args) -> None:
        import cairo

        win = self.get_window()
        if win is not None:
            win.input_shape_combine_region(cairo.Region(), 0, 0)

    def _animate(self) -> bool:
        if self.get_visible():
            self.phase = (self.phase + 0.09) % (math.pi * 2)
            self.area.queue_draw()
        return True

    def show_status(self, mode: str, count: int = 0) -> None:
        self.mode = mode
        self.count = count
        if not self.get_visible():
            self.show_all()
            self._make_click_through()
        else:
            self.area.queue_draw()
        self._place()

    def hide_banner(self) -> None:
        if self.get_visible():
            self.hide()

    def _label_text(self) -> str:
        if self.preview and self.mode in ("listening", "processing", "error"):
            return self.preview
        if self.mode == "listening":
            if self.count > 0:
                return f"正在语音输入 · 已发送 {self.count} 段 · 再按 Ctrl+Alt 结束"
            return "正在语音输入 · 再按 Ctrl+Alt 结束"
        if self.mode == "processing":
            return "正在识别剩余片段 · 马上结束…"
        if self.mode == "done":
            if self.count > 0:
                return f"语音输入结束 · 已发送粘贴 {self.count} 段"
            return "语音输入已结束"
        return "语音输入状态异常"

    def _place(self) -> bool:
        display = Gdk.Display.get_default()
        if display is None:
            return False
        seat = display.get_default_seat()
        ptr = seat.get_pointer() if seat else None
        if ptr:
            pos = ptr.get_position()
            px, py = int(pos[-2]), int(pos[-1])
        else:
            px, py = self._last_pos
        monitor = display.get_monitor_at_point(px, py) or display.get_primary_monitor()
        geo = monitor.get_workarea() if monitor else None
        gw, gh = self.get_size()
        gw = gw or 360
        gh = gh or 54
        x, y = px + 20, py + 22
        if geo:
            if x + gw > geo.x + geo.width:
                x = max(geo.x, px - gw - 16)
            if y + gh > geo.y + geo.height:
                y = max(geo.y, py - gh - 16)
            x = max(geo.x, min(x, geo.x + geo.width - gw))
            y = max(geo.y, min(y, geo.y + geo.height - gh))
        self._last_pos = (x, y)
        self.move(int(x), int(y))
        return False

    def _follow(self) -> bool:
        if not self.controller.session_active:
            return False
        display = Gdk.Display.get_default()
        seat = display.get_default_seat() if display else None
        ptr = seat.get_pointer() if seat else None
        if ptr:
            pos = ptr.get_position()
            px, py = int(pos[-2]), int(pos[-1])
            ox, oy = self._last_pos
            if abs(px - (ox - 20)) > 90 or abs(py - (oy - 22)) > 90:
                self._place()
        return True

    def _draw(self, _widget, context) -> bool:

        width, height = self.get_size()
        context.set_operator(1)  # cairo.OPERATOR_SOURCE
        context.set_source_rgba(0, 0, 0, 0)
        context.paint()
        context.set_operator(2)  # cairo.OPERATOR_OVER

        palette = {
            "listening": (1.0, 0.32, 0.28),
            "processing": (0.42, 0.70, 1.0),
            "done": (0.38, 0.90, 0.52),
            "error": (1.0, 0.35, 0.35),
        }
        color = palette.get(self.mode, palette["listening"])

        radius = 16
        x0, y0, w, h = 2, 2, width - 4, height - 4
        context.new_sub_path()
        context.arc(x0 + w - radius, y0 + radius, radius, -math.pi / 2, 0)
        context.arc(x0 + w - radius, y0 + h - radius, radius, 0, math.pi / 2)
        context.arc(x0 + radius, y0 + h - radius, radius, math.pi / 2, math.pi)
        context.arc(x0 + radius, y0 + radius, radius, math.pi, 3 * math.pi / 2)
        context.close_path()
        context.set_source_rgba(0.06, 0.08, 0.12, 0.94)
        context.fill_preserve()
        context.set_line_width(2.6)
        context.set_source_rgba(*color, 0.95)
        context.stroke()

        pulse = (math.sin(self.phase * 2.2) + 1) / 2
        dot_alpha = 0.45 + 0.55 * pulse if self.mode == "listening" else 0.95
        context.arc(24, height / 2, 7, 0, math.tau)
        context.set_source_rgba(*color, dot_alpha)
        context.fill()

        layout = PangoCairo.create_layout(context)
        desc = Pango.FontDescription.from_string("Sans Bold 14")
        layout.set_font_description(desc)
        layout.set_text(self._label_text(), -1)
        _ink, logical = layout.get_extents()
        text_w = logical.width / Pango.SCALE
        text_h = logical.height / Pango.SCALE
        context.move_to(42, (height - text_h) / 2)
        context.set_source_rgba(1, 1, 1, 0.98)
        PangoCairo.show_layout(context, layout)

        needed_w = int(text_w + 62)
        needed_h = 54
        if abs(width - needed_w) > 4 or abs(height - needed_h) > 4:
            self.area.set_size_request(needed_w, needed_h)
            self.resize(needed_w, needed_h)
            self._place()
        return False


class DictationApplication:
    def __init__(
        self,
        model_path: Path,
        port: int,
        device: str,
        hotkey: str,
        silence_ms: int,
        prefs_path: Path | None = None,
        asr_idle_seconds: int = 60,
    ) -> None:
        self.silence_ms = silence_ms
        self.asr_idle_seconds = max(0, asr_idle_seconds)
        self.prefs = PrefsStore(prefs_path)
        self.polisher = LLMPolisher()
        self.hotkey_label = hotkey.upper().replace("CTRL", "Ctrl").replace("ALT", "Alt")
        self.x11 = X11Controller()
        self.asr = ASRClient(model_path, port, device)
        self.segments: queue.Queue[tuple[bytes, Session]] = queue.Queue()
        self.recorder = AudioRecorder(self.segments, silence_ms)
        self.bubble = Bubble(self)
        self.hotkey = HotkeyListener(self._on_hotkey, hotkey, self.cancel_recording)
        self.target_window: int | None = None
        self.last_text = ""
        self.asr_ready = False
        self._asr_warming = False
        self.last_asr_activity = 0.0
        self.closed = False
        self.session_active = False
        self.delivered_count = 0
        self.error_count = 0
        self.asr_lock = threading.Lock()
        self.session = Session(None)
        self._clip_restore = {}
        self.pending_text = ""
        self._preview_inflight = False
        self._preview_key = None
        self._polish_slots = threading.BoundedSemaphore(2)
        self._stop_lock = threading.RLock()
        self._pending_stop_gen = 0
        self._pending_stop_active = False
        GLib.timeout_add(600, self._maybe_preview)
        self.banner = StatusBanner(self)
        GLib.timeout_add(350, self.banner._follow)

    def start(self) -> None:
        files = ["dictation.py", "dictation_devices.py", "dictation_polish.py", "workers/asr_hf.py"]
        build = hashlib.sha256(b"".join((ROOT_DIR / f).read_bytes() for f in files)).hexdigest()[:12]
        print(f"[dictation] build={build} pid={os.getpid()} mode={self.asr.device}", flush=True)
        self.bubble.show_all()
        self.hotkey.start()
        try:
            self.recorder.ensure_running()
        except Exception as exc:
            print(
                f"[dictation] 常驻麦克风预启动失败（按键时会重试）：{exc}", file=sys.stderr, flush=True
            )
        threading.Thread(target=self._transcribe_loop, name="dictation-asr-loop", daemon=True).start()
        self.bubble.set_state(
            "idle",
            "语音输入已就绪（按需唤醒）· 按 Ctrl+Alt 启动 ASR 并开始说话",
        )
        if self.asr_idle_seconds > 0:
            GLib.timeout_add_seconds(10, self._check_asr_idle)

    def _warm_asr(self) -> None:
        with self.asr_lock:
            if self.closed:
                self._asr_warming = False
                return
            try:
                self.asr.ensure_ready(new_session=True)
            except Exception as exc:
                self._asr_warming = False
                self.asr_ready = False
                GLib.idle_add(self._set_error, f"ASR 加载失败：{exc}")
                return
            self.asr_ready = True
            self.last_asr_activity = time.monotonic()
            self._asr_warming = False
        GLib.idle_add(self._set_idle)

    def _check_asr_idle(self) -> bool:
        if self.closed:
            return False
        if self.asr_idle_seconds <= 0:
            return True
        is_running = self.asr_ready or self.asr.process is not None
        if (
            is_running
            and not self.session_active
            and not self._asr_warming
            and self.segments.empty()
            and self.segments.unfinished_tasks == 0
            and self.last_asr_activity > 0.0
            and (time.monotonic() - self.last_asr_activity) >= self.asr_idle_seconds
        ):
            threading.Thread(
                target=self._unload_asr_if_idle,
                name="dictation-asr-idle-unload",
                daemon=True,
            ).start()
        return True

    def _unload_asr_if_idle(self) -> None:
        if not self.asr_lock.acquire(blocking=False):
            return
        try:
            if (
                self.closed
                or self.session_active
                or self._asr_warming
                or self._pending_stop_active
                or not self.segments.empty()
                or self.segments.unfinished_tasks > 0
                or self.last_asr_activity <= 0.0
                or (time.monotonic() - self.last_asr_activity) < self.asr_idle_seconds
            ):
                return
            if self.asr_ready or self.asr.process is not None:
                self.asr.shutdown()
                self.asr_ready = False
                print(f"[dictation] 闲置 {self.asr_idle_seconds}s，ASR 专用进程已退出", flush=True)
                GLib.idle_add(self._set_tooltip_safe, f"已休眠 · 按 {self.hotkey_label} 唤醒")
        finally:
            self.asr_lock.release()

    def _set_idle(self) -> bool:
        if not self.session_active and self.bubble.state in {"warming", "success", "error"}:
            self.bubble.set_state("idle")
        return False

    def _set_error(self, detail: str) -> bool:
        self.bubble.set_state("error", detail)
        return False

    def _on_hotkey(self) -> bool:
        self.toggle_recording()
        return False

    def toggle_recording(self) -> None:
        if self.session_active:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self) -> None:
        with self._stop_lock:
            if self.session_active:
                return
            if self._pending_stop_active:
                self._pending_stop_active = False
                self._pending_stop_gen += 1
                self.recorder.stop_session()
        self.session.watch_stop.set()
        self.last_asr_activity = time.monotonic()
        self.delivered_count = 0
        self.error_count = 0
        self.target_window = self.x11.active_window()
        self.session = Session(self.target_window, focus=self.x11.focus())
        self._preview_key = None
        self.banner.preview = ""
        self.session_active = True
        try:
            self.recorder.start(self.session)
        except Exception as exc:
            self.session_active = False
            self._set_error(f"无法打开麦克风：{exc}")
            return
        if not self._asr_warming:
            self._asr_warming = True
            self.bubble.set_state("listening", "已开始录音，正在检查可用设备…")
            threading.Thread(target=self._warm_asr, name="dictation-asr-wakeup", daemon=True).start()
        else:
            self.bubble.set_state("listening")
        self.session.title = self.x11.title(self.target_window)
        self.banner.show_status("listening", 0)
        self._prewarm_llm_in_background()
        if self.prefs.get().get("play_start_sound", False):
            self._play_sound("start.wav")

    def _prewarm_llm_in_background(self) -> None:
        prefs = self.prefs.get()
        llm_cfg = prefs.get("llm_polish", {})
        if llm_cfg.get("enabled") and llm_cfg.get("prewarm_on_record", True):
            threading.Thread(
                target=self.polisher.prewarm,
                args=(llm_cfg,),
                name="dictation-llm-prewarm",
                daemon=True,
            ).start()

    def _play_sound(self, name: str) -> None:
        path = ROOT_DIR / "sounds" / name
        if not path.is_file():
            return
        try:
            subprocess.Popen(
                ["paplay", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

    def cancel_recording(self) -> None:
        with self._stop_lock:
            had_pending_stop = self._pending_stop_active
            self._pending_stop_gen += 1
            self._pending_stop_active = False
            if not self.session_active and not had_pending_stop and not self.segments.unfinished_tasks:
                return
            self.session_active = False
            self.session.cancelled.set()
            self.session.watch_stop.set()
            self.recorder.stop_session(discard=True)
        self.banner.hide_banner()
        self.bubble.set_state("idle", "已取消剩余听写")

    def stop_recording(self, drain_ms: int = 250) -> None:
        with self._stop_lock:
            if not self.session_active:
                return
            self.session_active = False
            self._pending_stop_gen += 1
            gen = self._pending_stop_gen
            self._pending_stop_active = True
        threading.Thread(
            target=_watch_user_input,
            args=(self.session.edited, self.session.watch_stop),
            name="dictation-watch",
            daemon=True,
        ).start()
        self.bubble.set_state("processing", "正在收尾收音…")
        self.banner.show_status("processing")
        threading.Thread(
            target=self._complete_stop_after_drain,
            args=(gen, max(0, drain_ms) / 1000.0),
            name=f"dictation-stop-drain-{gen}",
            daemon=True,
        ).start()

    def _complete_stop_after_drain(self, gen: int, delay: float) -> None:
        if delay > 0:
            time.sleep(delay)
        with self._stop_lock:
            if gen != self._pending_stop_gen or not self._pending_stop_active or self.closed:
                return
            self._pending_stop_active = False
            self.recorder.stop_session()
            session = self.session
        self._play_sound("end.wav")
        if self.segments.unfinished_tasks > 0 and not self.session_active:
            GLib.idle_add(self._set_processing_ui_safe)
        threading.Thread(
            target=self._wait_drain, args=(session,), name="dictation-drain-wait", daemon=True
        ).start()

    def _set_processing_ui_safe(self) -> bool:
        if not self.session_active and not self.closed and not self.session.cancelled.is_set():
            self.bubble.set_state("processing")
            self.banner.show_status("processing")
        return False

    def _wait_drain(self, session):
        self.segments.join()
        session.watch_stop.set()
        GLib.idle_add(self._on_session_finished, session)

    def _on_session_finished(self, session):
        if (
            self.session_active
            or self.closed
            or session is not self.session
            or session.cancelled.is_set()
        ):
            return False
        self.banner.preview = ""
        if session.draft or self.error_count:
            msg = "未自动输入 · 右键复制待取回文字" if session.draft else "部分识别失败，请重试"
            self.banner.preview = msg
            self.banner.show_status("error")
            self.bubble.set_state("error", msg)
        else:
            self.banner.show_status("done", self.delivered_count)
            self.bubble.set_state("success", f"本次已发送 {self.delivered_count} 段")
        GLib.timeout_add(2200, self._finish_banner_and_idle, session)
        return False

    def _finish_banner_and_idle(self, session):
        if session is self.session and not self.session_active:
            self.banner.hide_banner()
            self._return_to_ready()
        return False

    def _preview(self, session, text, cut=None):
        if session is not self.session or session.cancelled.is_set() or self.closed:
            return False
        if cut is not None and (not self.session_active or cut != self.recorder.cut_id):
            return False
        self.banner.preview = " · ".join(("听写预览", text.replace("\n", " ")[-36:])) if text else ""
        self.banner.area.queue_draw()
        return False

    def _maybe_preview(self):
        if self.closed:
            return False
        if (
            self.session_active
            and self.asr_ready
            and not self._asr_warming
            and not self._preview_inflight
            and self.asr.device in ("cuda", "rocm")
            and not self.segments.unfinished_tasks
            and self.prefs.get().get("live_preview", True)
        ):
            cut, pcm = self.recorder.preview()
            key = (cut, len(pcm) // (4 * SAMPLE_RATE * 2))
            if key[1] and key != self._preview_key:
                self._preview_key = key
                self._preview_inflight = True
                threading.Thread(
                    target=self._decode_preview,
                    args=(self.session, cut, pcm[-8 * SAMPLE_RATE * 2 :]),
                    name="dictation-preview",
                    daemon=True,
                ).start()
        return True

    def _decode_preview(self, session, cut, pcm):
        try:
            if not self.asr_lock.acquire(blocking=False):
                return
            try:
                if (
                    session is not self.session
                    or not self.session_active
                    or self.segments.unfinished_tasks
                ):
                    return
                # Speculative display only. No model reload, network polishing or history.
                text = self.asr._decode(pcm, "", preview=True)
                GLib.idle_add(self._preview, session, normalize_dictation(text), cut)
            finally:
                self.asr_lock.release()
        except Exception as exc:
            print(f"[dictation] 跳过临时预览：{exc}", file=sys.stderr)
        finally:
            self._preview_inflight = False

    def _polish_once(self, session, text, cfg, terms, win_class):
        if not cfg.get("enabled") or not text:
            return text, "off", 0
        try:
            limit = min(5.0, max(0.0, float(cfg.get("wait_ms", 1600)) / 1000))
        except (ValueError, TypeError):
            limit = 1.6
        if not limit or not self._polish_slots.acquire(blocking=False):
            return text, "skipped", 0
        started = time.monotonic()
        result = queue.Queue(maxsize=1)
        context = session.context

        def run():
            try:
                result.put(
                    self.polisher.polish(text, cfg, terms, app_context=win_class, context_text=context)
                )
            except Exception as exc:
                result.put((text, type(exc).__name__))
            finally:
                self._polish_slots.release()

        threading.Thread(target=run, name="dictation-polish", daemon=True).start()
        try:
            final, status = result.get(timeout=limit)
        except queue.Empty:
            final, status = text, "timeout"
        if status != "ok" or not safe_polish(text, final):
            if status == "ok":
                status = "guarded"
            final = text
        return final, status, int((time.monotonic() - started) * 1000)

    def _transcribe_loop(self):
        while not self.closed:
            try:
                pcm, session = self.segments.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                if session.cancelled.is_set():
                    continue
                prefs = self.prefs.get()
                win = self.x11.window_class(session.target)
                terms = select_terms(prefs, win, session.context, session.title)
                # Short hints for recognition. The full dictionary is only used by the text polisher.
                hints = terms[:6]
                ctx = build_asr_context(hints, session.context[-120:])
                with self.asr_lock:
                    if session.cancelled.is_set() or self.closed:
                        continue
                    start = time.monotonic()
                    raw = self.asr.transcribe(pcm, context_text=ctx).strip()
                    if echoes_terms(raw, hints, session.context):
                        raw = self.asr.transcribe(pcm).strip()
                        if echoes_terms(raw, hints):
                            raise ValueError("识别结果疑似复述词典")
                    self.asr_ready = True
                    self.last_asr_activity = time.monotonic()
                    asr_ms = int((self.last_asr_activity - start) * 1000)
                if not raw or session.cancelled.is_set():
                    if not raw and session is self.session:
                        self.error_count += 1
                    continue
                local = normalize_dictation(
                    apply_correction_rules(raw, prefs.get("correction_rules", []))
                )
                if not local:
                    continue
                GLib.idle_add(self._preview, session, local)
                final, status, ms = self._polish_once(session, local, prefs["llm_polish"], terms, win)
                session.context = (session.context + "\n" + final)[-600:]
                done = threading.Event()
                delivery = {}
                GLib.idle_add(self._deliver_segment, session, final, delivery, done)
                while not self.closed and not done.wait(0.2):
                    pass
                state = delivery.get("state", "cancelled")
                append_history(
                    raw,
                    local,
                    final if state == "sent" else "",
                    status,
                    ms,
                    win,
                    delivery=state,
                    candidate=final,
                )
                print(f"[dictation] ASR {asr_ms}ms polish={status} {ms}ms delivery={state}", flush=True)
            except Exception as exc:
                print(f"[dictation] 转写失败：{exc}", file=sys.stderr, flush=True)
                if session is self.session:
                    self.error_count += 1
            finally:
                self.segments.task_done()

    def _deliver_segment(self, session, text, delivery, done):
        try:
            if session.cancelled.is_set() or self.closed:
                return False
            sent = False
            try:
                if session is self.session and not session.edited.is_set() and not session.draft:
                    title = self.x11.title(session.target)
                    if (not session.title or session.title == title) and (
                        not session.focus or session.focus == self.x11.focus()
                    ):
                        sent = self._paste_text(text, session.target)
            except Exception as exc:
                print(f"[dictation] 粘贴失败：{exc}", file=sys.stderr)
            self.last_text = text
            if sent:
                self.delivered_count += 1
                delivery["state"] = "sent"
            else:
                session.draft += text
                self.pending_text += text
                delivery["state"] = "saved"
                self._set_tooltip_safe("文字已暂存 · 右键复制待取回文字")
            if session is self.session:
                self.banner.preview = "" if sent else "未自动输入 · 右键复制待取回文字"
                if self.session_active:
                    self.banner.show_status("listening", self.delivered_count)
        finally:
            done.set()
        return False

    def _open_prefs_file(self) -> None:
        try:
            subprocess.Popen(
                ["xdg-open", str(self.prefs.path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as exc:
            self.bubble.set_state("error", f"无法打开配置文件：{exc}")
            GLib.timeout_add(2000, self._return_to_ready)

    def _repeat_last_text(self) -> None:
        target = self.x11.active_window()
        if self._paste_text(self.last_text, target):
            self.bubble.set_state("success", "已重新输入上次文字")
            GLib.timeout_add(1500, self._return_to_ready)

    def _set_tooltip_safe(self, text: str) -> bool:
        if not self.closed:
            self.bubble.set_tooltip_text(text)
        return False

    def _paste_text(self, text, target_window):
        if not text or not target_window or self.x11.active_window() != target_window:
            return False
        if "\n" in text or "\r" in text or "\x00" in text:
            return False
        # Keep the original selection across back-to-back pastes, not the last transcript.
        for sel in (Gdk.SELECTION_CLIPBOARD, Gdk.SELECTION_PRIMARY):
            clip = Gtk.Clipboard.get(sel)
            current = clip.wait_for_text()
            prior = self._clip_restore.get(sel)
            original = prior[1] if prior and prior[0] == current else current
            if original is None and sel == Gdk.SELECTION_CLIPBOARD and clip.wait_is_image_available():
                original = clip.wait_for_image()
            self._clip_restore[sel] = (text, original)
            clip.set_text(text, -1)
        self._clip_generation = getattr(self, "_clip_generation", 0) + 1
        GLib.timeout_add(900, self._restore_clipboards, self._clip_generation)
        sent = self.x11.paste(target_window)
        if not sent:
            self._restore_clipboards()
        return sent

    def _restore_clipboards(self, gen=None):
        if gen is not None and gen != self._clip_generation:
            return False
        saved, self._clip_restore = self._clip_restore, {}
        for sel, (text, old) in saved.items():
            clip = Gtk.Clipboard.get(sel)
            if clip.wait_for_text() == text:
                if old is None:
                    clip.clear()
                elif not isinstance(old, str):
                    clip.set_image(old)
                    clip.store()
                else:
                    clip.set_text(old, -1)
                    if sel == Gdk.SELECTION_CLIPBOARD:
                        clip.store()
        return False

    def _copy_pending(self):
        self._restore_clipboards()
        clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clip.set_text(self.pending_text, -1)
        clip.store()
        self.pending_text = ""
        self._set_tooltip_safe("已复制暂存文字")

    def _learn(self):
        dialog = Gtk.Dialog(title="记住一处纠错", transient_for=self.bubble, modal=True)
        dialog.add_buttons("取消", Gtk.ResponseType.CANCEL, "记住", Gtk.ResponseType.OK)
        box = dialog.get_content_area()
        box.set_border_width(16)
        box.set_spacing(8)
        before, after = Gtk.Entry(), Gtk.Entry()
        before.set_placeholder_text("误识别的短语（至少两个字）")
        after.set_placeholder_text("以后写成…")
        if self.last_text:
            box.add(Gtk.Label(label="上句：" + self.last_text[-36:], selectable=True))
        box.add(before)
        box.add(after)
        notice = Gtk.Label(label="保存后按字面替换，并加入个人词典")
        box.add(notice)
        dialog.show_all()
        try:
            while dialog.run() == Gtk.ResponseType.OK:
                try:
                    self.prefs.remember(before.get_text(), after.get_text())
                    break
                except (ValueError, OSError) as exc:
                    notice.set_text(str(exc))
        finally:
            dialog.destroy()

    def _return_to_ready(self) -> bool:
        if not self.session_active and self.bubble.state not in {"listening", "warming"}:
            self.bubble.set_state("idle")
        return False

    def show_menu(self, event) -> None:
        menu = Gtk.Menu()
        dev_label = {"rocm": "7900 XTX", "cuda": "V100", "cpu": "CPU", "auto": "自动选卡"}[
            self.asr.device
        ]
        if self.asr_ready:
            status_text = "已就绪"
        elif self._asr_warming:
            status_text = "加载中"
        else:
            status_text = (
                f"按需休眠（闲置{self.asr_idle_seconds}s释放显存）"
                if self.asr_idle_seconds > 0
                else "未加载"
            )
        state = Gtk.MenuItem(label=f"Qwen3-ASR ({dev_label}) · {status_text}")
        state.set_sensitive(False)
        menu.append(state)
        menu.append(Gtk.SeparatorMenuItem())
        hint = Gtk.MenuItem(label=f"按 {self.hotkey_label} 或点悬浮球 开始/结束")
        hint.set_sensitive(False)
        menu.append(hint)
        seg_hint = Gtk.MenuItem(label=f"静音 {self.silence_ms / 1000:g} 秒自动成段输入")
        seg_hint.set_sensitive(False)
        menu.append(seg_hint)
        repeat = Gtk.MenuItem(label="再次输入上次文字")
        repeat.set_sensitive(bool(self.last_text))
        repeat.connect("activate", lambda *_: self._repeat_last_text())
        menu.append(repeat)
        if self.pending_text:
            pending = Gtk.MenuItem(label="复制待取回文字（未自动输入）")
            pending.connect("activate", lambda *_: self._copy_pending())
            menu.append(pending)
        learn = Gtk.MenuItem(label="记住一处纠错…")
        learn.connect("activate", lambda *_: self._learn())
        menu.append(learn)
        if self.session_active or self.segments.unfinished_tasks:
            cancel = Gtk.MenuItem(label="取消剩余听写 · Esc")
            cancel.connect("activate", lambda *_: self.cancel_recording())
            menu.append(cancel)
        menu.append(Gtk.SeparatorMenuItem())
        llm_cfg = self.prefs.get().get("llm_polish", {})
        llm_item = Gtk.CheckMenuItem(label="AI 大模型修正（1235 优先，失败切 DeepSeek）")
        llm_item.set_active(bool(llm_cfg.get("enabled")))
        llm_item.connect(
            "toggled",
            lambda item: self.prefs.set_llm_enabled(item.get_active()),
        )
        menu.append(llm_item)
        edit_prefs = Gtk.MenuItem(label="编辑个人词典与偏好文件…")
        edit_prefs.connect("activate", lambda *_: self._open_prefs_file())
        menu.append(edit_prefs)
        menu.append(Gtk.SeparatorMenuItem())
        quit_item = Gtk.MenuItem(label="退出悬浮球")
        quit_item.connect("activate", lambda *_: self.quit())
        menu.append(quit_item)
        menu.show_all()
        menu.popup_at_pointer(event)

    def quit(self) -> None:
        with self._stop_lock:
            if self.closed:
                return
            self.closed = True
            self.session_active = False
            self._pending_stop_gen += 1
            self._pending_stop_active = False
        self.session.cancelled.set()
        self.session.watch_stop.set()
        self.banner.hide_banner()
        self._restore_clipboards()
        self.recorder.close()
        self.asr.close()
        self.x11.close()
        Gtk.main_quit()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Voice AI desktop dictation bubble")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(os.getenv("ASR_MODEL", str(DEFAULT_MODEL))),
        help="Qwen3-ASR model directory",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("DICTATION_ASR_PORT", "8770")),
        help="dedicated local ASR worker port",
    )
    parser.add_argument(
        "--asr-device",
        choices=["auto", "rocm", "cuda", "cpu"],
        default=os.getenv("DICTATION_ASR_DEVICE", "auto"),
        help="ASR inference device (auto: 7900 XTX, V100, CPU)",
    )
    parser.add_argument(
        "--hotkey",
        default=os.getenv("DICTATION_HOTKEY", "ctrl+alt"),
        help="toggle hotkey chord, e.g. ctrl+alt, ctrl+space",
    )
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=int(os.getenv("DICTATION_SILENCE_MS", str(SILENCE_SEGMENT_MS))),
        help="silence duration in ms that ends a speech segment (default 1200)",
    )
    parser.add_argument(
        "--prefs",
        type=Path,
        default=DEFAULT_PREFS_PATH,
        help="hot-reloaded personal dictionary, correction rules and LLM polish JSON",
    )
    parser.add_argument(
        "--asr-idle-seconds",
        type=int,
        default=int(os.getenv("DICTATION_ASR_IDLE_SECONDS", "60")),
        help="idle timeout in seconds before shutting down the ASR worker to free VRAM (0 disables, default 60)",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if os.getenv("XDG_SESSION_TYPE", "x11").lower() != "x11":
        print("当前版本仅支持 X11 会话；Wayland 不允许通用的全局按键和文本注入。", file=sys.stderr)
        return 2
    instance = SingleInstance()
    try:
        instance.acquire()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    application = DictationApplication(
        arguments.model,
        arguments.port,
        arguments.asr_device,
        arguments.hotkey,
        arguments.silence_ms,
        arguments.prefs,
        arguments.asr_idle_seconds,
    )

    def handle_signal(_signum, _frame) -> None:
        GLib.idle_add(application.quit)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    application.start()
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
