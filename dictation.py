from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import math
import os
import queue
import re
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
from pathlib import Path
from typing import Callable

from dictation_polish import (
    DEFAULT_PREFS_PATH,
    LLMPolisher,
    PrefsStore,
    append_history,
    apply_correction_rules,
    apply_pinyin_hotwords,
    build_asr_context,
)

import numpy as np


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = Path("/media/pan/未来/LLM/qwen/Qwen3-ASR-1.7B-hf")
SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * 2 * FRAME_MS // 1000
SILENCE_SEGMENT_MS = 3_000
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

    def paste(self, target: int | None, refocus: bool = True) -> bool:
        if not target:
            return False
        if refocus and self.active_window() != target:
            root = X11.XDefaultRootWindow(self.display)
            active_atom = X11.XInternAtom(self.display, b"_NET_ACTIVE_WINDOW", False)

            class ClientData(ctypes.Union):
                _fields_ = [
                    ("bytes", ctypes.c_char * 20),
                    ("shorts", ctypes.c_short * 10),
                    ("longs", ctypes.c_long * 5),
                ]

            class ClientMessage(ctypes.Structure):
                _fields_ = [
                    ("type", ctypes.c_int),
                    ("serial", ctypes.c_ulong),
                    ("send_event", ctypes.c_int),
                    ("display", ctypes.c_void_p),
                    ("window", ctypes.c_ulong),
                    ("message_type", ctypes.c_ulong),
                    ("format", ctypes.c_int),
                    ("data", ClientData),
                ]

            message = ClientMessage()
            message.type = 33  # ClientMessage
            message.display = self.display
            message.window = target
            message.message_type = active_atom
            message.format = 32
            message.data.longs[0] = 2  # source indication: pager/application
            message.data.longs[1] = self.CURRENT_TIME
            X11.XSendEvent(
                self.display,
                root,
                False,
                self.SUBSTRUCTURE_NOTIFY_MASK | self.SUBSTRUCTURE_REDIRECT_MASK,
                ctypes.byref(message),
            )
            X11.XFlush(self.display)
            time.sleep(0.14)
        # Shift+Insert is the common X11 text-paste binding shared by GTK, Qt,
        # browsers and terminal emulators. Ctrl+V is intentionally avoided:
        # terminals use it for quoted input and web terminals may interpret it
        # as an image-paste request.
        shift = self._keycode(b"Shift_L")
        insert = self._keycode(b"Insert")
        if not shift or not insert:
            return False
        XTEST.XTestFakeKeyEvent(self.display, shift, True, 0)
        XTEST.XTestFakeKeyEvent(self.display, insert, True, 0)
        XTEST.XTestFakeKeyEvent(self.display, insert, False, 0)
        XTEST.XTestFakeKeyEvent(self.display, shift, False, 0)
        X11.XFlush(self.display)
        return True

    def undo(self) -> bool:
        """Send Ctrl+Z to undo the immediately preceding paste in GUI apps."""
        ctrl = self._keycode(b"Control_L")
        key_z = self._keycode(b"z")
        if not ctrl or not key_z:
            return False
        XTEST.XTestFakeKeyEvent(self.display, ctrl, True, 0)
        XTEST.XTestFakeKeyEvent(self.display, key_z, True, 0)
        XTEST.XTestFakeKeyEvent(self.display, key_z, False, 0)
        XTEST.XTestFakeKeyEvent(self.display, ctrl, False, 0)
        X11.XFlush(self.display)
        return True


_TERMINAL_CLASS_RE = re.compile(
    r"(gnome-terminal|konsole|xterm|alacritty|kitty|wezterm|terminator|tilix|"
    r"xfce4-terminal|lxterminal|st-256color|urxvt|foot|rio|ghostty)",
    re.IGNORECASE,
)


def _is_terminal_window(win_class: str) -> bool:
    return bool(win_class and _TERMINAL_CLASS_RE.search(win_class))


def _watch_user_input(cancel_event: threading.Event, stop_event: threading.Event) -> None:
    """Cancel pending async LLM replacement if the user presses any key or mouse button."""
    display = X11.XOpenDisplay(None)
    if not display:
        return
    try:
        root = X11.XDefaultRootWindow(display)
        # Allow Shift+Insert release keys from our own paste to settle first.
        if stop_event.wait(0.2):
            return
        baseline = (ctypes.c_ubyte * 32)()
        X11.XQueryKeymap(display, baseline)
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

    def __init__(self, callback: Callable[[], None], spec: str = "ctrl+alt") -> None:
        self.callback = callback
        self.spec = spec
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

        def down(codes: list[int]) -> bool:
            return any((keys[c >> 3] >> (c & 7)) & 1 for c in codes)

        self.running.set()
        try:
            while True:
                X11.XQueryKeymap(display, keys)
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

    def __init__(self, silence_ms: int = SILENCE_SEGMENT_MS, max_seconds: float = MAX_SEGMENT_SECONDS) -> None:
        self.silence_limit_ms = silence_ms
        self.max_bytes = int(max_seconds * SAMPLE_RATE * 2)
        self.min_bytes = int(0.15 * SAMPLE_RATE * 2)
        self.pre_roll: deque[bytes] = deque(maxlen=80)
        self.pre_roll_voice: deque[bool] = deque(maxlen=80)
        self.recent: deque[bool] = deque(maxlen=5)
        self.reset()

    def reset(self) -> None:
        self.frames = bytearray()
        self.in_voice = False
        self.silence_ms = 0
        self.pre_roll.clear()
        self.pre_roll_voice.clear()
        self.recent.clear()

    def _after_cut(self) -> None:
        # Keep pre_roll rolling across cuts so speech right at the boundary is never dropped.
        self.frames = bytearray()
        self.in_voice = False
        self.silence_ms = 0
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
            pcm = self._emit(trim_keep_ms=self.silence_limit_ms)
            timed_cut = self.silence_ms >= self.silence_limit_ms
            self._after_cut()
            if not timed_cut:
                self.pre_roll.clear()
                self.pre_roll_voice.clear()
            return pcm
        return None

    def _emit(self, trim_keep_ms: int = 0, final: bool = False) -> bytes:
        if self.in_voice and len(self.frames) >= self.min_bytes:
            pcm = bytes(self.frames)
            if self.silence_ms > trim_keep_ms:
                trim = min(len(pcm) // 2 * 2, int((self.silence_ms - trim_keep_ms) / 1000 * SAMPLE_RATE * 2))
                pcm = pcm[: len(pcm) - trim]
            return pcm
        min_voice = 1 if final else 2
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
        pcm = self._emit(trim_keep_ms=800 if not final else self.silence_limit_ms, final=final)
        self.reset()
        return pcm


class AudioRecorder:
    RING_FRAMES = 75
    SEED_FRAMES = 40

    def __init__(self, out_queue: queue.Queue, silence_ms: int = SILENCE_SEGMENT_MS) -> None:
        self.silence_ms = silence_ms
        self.out_queue = out_queue
        self.target_window: int | None = None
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

    def start(self, target_window: int | None = None) -> None:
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
                self.segmenter.feed(chunk, voice)
            self.voice_started = False
            self._capturing = True

    def _read(self, process: subprocess.Popen[bytes], stop_event: threading.Event) -> None:
        try:
            import webrtcvad

            vad = webrtcvad.Vad(2)
        except ImportError:
            vad = None
        noise_rms = 0.006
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
                energetic = rms >= max(0.009, noise_rms * 2.1)
                voice = (vad_voice and energetic or rms >= max(0.016, noise_rms * 2.6)) if vad else energetic
                if not voice:
                    noise_rms = noise_rms * 0.985 + rms * 0.015
                self._handle_frame(chunk, voice, min(1.0, rms / 0.11))
        with self._lock:
            if self.process is process and not self._closed:
                print("[dictation] 警告：常驻麦克风流意外断开，下次按键时将自动重建", flush=True)

    def _handle_frame(self, chunk: bytes, voice: bool, level: float) -> None:
        out_target = None
        segment = None
        with self._lock:
            self.level = level
            self._seq += 1
            self._ring.append((self._seq, chunk, voice))
            if self._capturing and not self._closed:
                segment = self.segmenter.feed(chunk, voice)
                if segment:
                    self.voice_started = True
                    out_target = self.target_window
        if segment:
            self.out_queue.put((segment, out_target))

    def stop_session(self, discard: bool = False) -> None:
        with self._lock:
            self._session_end_seq = self._seq
            if not self._capturing:
                self.segmenter.reset()
                return
            self._capturing = False
            tail = b"" if discard else self.segmenter.flush(final=True)
            self.segmenter.reset()
            target = self.target_window
        if tail:
            self.out_queue.put((tail, target))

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
    def __init__(self, model_path: Path, port: int, device: str = "cuda") -> None:
        self.model_path = model_path.expanduser().resolve()
        self.port = port
        self._preferred_device = device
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
            with urllib.request.urlopen(request, timeout=timeout) as response:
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
        environment = os.environ.copy()
        environment.update(
            {
                "ASR_MODEL": str(self.model_path),
                "ASR_SERVICE_PORT": str(self.port),
                "CUDA_VISIBLE_DEVICES": (
                    environment.get("DICTATION_CUDA_VISIBLE_DEVICES", "0")
                    if self.device == "cuda"
                    else ""
                ),
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": environment.get("DICTATION_CPU_THREADS", "8"),
                "MKL_NUM_THREADS": environment.get("DICTATION_CPU_THREADS", "8"),
            }
        )
        python = ROOT_DIR / ".venv-asr-hf" / "bin" / "python"
        if not python.is_file():
            raise RuntimeError("缺少 .venv-asr-hf，请先安装项目的 ASR 运行环境")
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

    def ensure_ready(self) -> dict:
        health = self.health()
        if health is None:
            self._start_worker()
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if self.process and self.process.poll() is not None:
                    raise RuntimeError("ASR worker 启动失败，请查看 logs/dictation-asr.log")
                health = self.health()
                if health:
                    break
                time.sleep(0.25)
            else:
                raise RuntimeError("ASR worker 启动超时")
        if health.get("loaded") and health.get("device") == self.device:
            return health
        try:
            return self._load(self.device)
        except RuntimeError:
            if self.device == "cpu":
                raise
            self.device = "cpu"
            return self._load("cpu")

    def _load(self, device: str) -> dict:
        payload = json.dumps(
            {"model_dir": str(self.model_path), "device": device}, ensure_ascii=False
        ).encode("utf-8")
        return self._request("POST", "/load", payload, "application/json", timeout=600)

    def transcribe(self, pcm16: bytes, context_text: str = "") -> str:
        self.ensure_ready()
        audio = np.frombuffer(pcm16, dtype="<i2").astype("<f4") / 32768.0
        extra = {}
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

    def unload_model(self) -> bool:
        health = self.health()
        if health is None or not health.get("loaded"):
            return True
        try:
            self._request("POST", "/unload", b"{}", "application/json", timeout=30)
        except Exception as exc:
            print(f"[dictation] ASR /unload 请求失败：{exc}", file=sys.stderr, flush=True)
        health = self.health()
        return bool(health and not health.get("loaded"))

    def shutdown(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        if self.log_file:
            try:
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None
        self.device = self._preferred_device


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
        "listening": "正在聆听 · 静音3秒自动成段输入 · 再按 Ctrl+Alt 结束",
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
        if self.mode == "listening":
            if self.count > 0:
                return f"正在语音输入 · 已自动输入 {self.count} 段 · 再按 Ctrl+Alt 结束"
            return "正在语音输入 · 再按 Ctrl+Alt 结束"
        if self.mode == "processing":
            return "正在识别剩余片段 · 马上结束…"
        if self.mode == "done":
            if self.count > 0:
                return f"语音输入结束 · 本次共输入 {self.count} 段"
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
        import cairo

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
        self.segments: queue.Queue[tuple[bytes, int | None]] = queue.Queue()
        self.recorder = AudioRecorder(self.segments, silence_ms)
        self.bubble = Bubble(self)
        self.hotkey = HotkeyListener(self._on_hotkey, hotkey)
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
        self._polish_gen = 0
        self._active_polish_cancel: threading.Event | None = None
        self._stop_lock = threading.RLock()
        self._pending_stop_gen = 0
        self._pending_stop_active = False
        self._thought_context: list[str] = []
        self._last_thought_ts = 0.0
        self.banner = StatusBanner(self)
        GLib.timeout_add(350, self.banner._follow)

    def start(self) -> None:
        self.bubble.show_all()
        self.hotkey.start()
        try:
            self.recorder.ensure_running()
        except Exception as exc:
            print(f"[dictation] 常驻麦克风预启动失败（按键时会重试）：{exc}", file=sys.stderr, flush=True)
        threading.Thread(target=self._transcribe_loop, name="dictation-asr-loop", daemon=True).start()
        self.bubble.set_state(
            "idle",
            "语音输入已就绪（按需唤醒）· 按 Ctrl+Alt 启动 ASR 并开始说话",
        )
        if self.asr_idle_seconds > 0:
            GLib.timeout_add_seconds(10, self._check_asr_idle)

    def _warm_asr(self) -> None:
        with self.asr_lock:
            if self.closed or self.asr_ready:
                self._asr_warming = False
                return
            try:
                self.asr.ensure_ready()
            except Exception as exc:
                self._asr_warming = False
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
                if self.asr.unload_model():
                    self.asr_ready = False
                    print(
                        f"[dictation] ASR 闲置超过 {self.asr_idle_seconds}s，已卸载模型真正释放显存（进程保留，按需重载）",
                        flush=True,
                    )
                    GLib.idle_add(
                        self._set_tooltip_safe,
                        f"语音输入已就绪（ASR 闲置 {self.asr_idle_seconds}s 已休眠释放显存）· 按 Ctrl+Alt 按需唤醒",
                    )
                else:
                    print(
                        "[dictation] ASR 闲置休眠未确认卸载成功，保持 loaded 状态以免误报",
                        file=sys.stderr,
                        flush=True,
                    )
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
        self._cancel_pending_polish()
        self.last_asr_activity = time.monotonic()
        self.delivered_count = 0
        self.error_count = 0
        self.target_window = self.x11.active_window()
        self.session_active = True
        try:
            self.recorder.start(self.target_window)
        except Exception as exc:
            self.session_active = False
            self._set_error(f"无法打开麦克风：{exc}")
            return
        if not self.asr_ready and not self._asr_warming:
            self._asr_warming = True
            self.bubble.set_state("listening", "正在边录音边按需唤醒 ASR…")
            threading.Thread(target=self._warm_asr, name="dictation-asr-wakeup", daemon=True).start()
        else:
            self.bubble.set_state("listening")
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
            if not self.session_active and not had_pending_stop:
                return
            self.session_active = False
            self.recorder.stop_session(discard=True)
        self.banner.hide_banner()
        self.bubble.set_state("idle" if self.asr_ready else "warming")

    def stop_recording(self, drain_ms: int = 250) -> None:
        with self._stop_lock:
            if not self.session_active:
                return
            self.session_active = False
            self._pending_stop_gen += 1
            gen = self._pending_stop_gen
            self._pending_stop_active = True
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
        self._play_sound("end.wav")
        if self.segments.unfinished_tasks > 0 and not self.session_active:
            GLib.idle_add(self._set_processing_ui_safe)
        threading.Thread(target=self._wait_drain, name="dictation-drain-wait", daemon=True).start()

    def _set_processing_ui_safe(self) -> bool:
        if not self.session_active and not self.closed:
            self.bubble.set_state("processing")
            self.banner.show_status("processing")
        return False

    def _wait_drain(self) -> None:
        self.segments.join()
        GLib.idle_add(self._on_session_finished)

    def _on_session_finished(self) -> bool:
        if self.session_active or self.closed:
            return False
        if self.error_count > 0 and self.delivered_count == 0:
            self.banner.show_status("error")
            self.bubble.set_state("error", "识别失败，请查看日志或重试")
            GLib.timeout_add(2200, self._finish_banner_and_idle)
            return False
        self.banner.show_status("done", self.delivered_count)
        self.bubble.set_state("success", f"本次输入 {self.delivered_count} 段")
        GLib.timeout_add(1700, self._finish_banner_and_idle)
        return False

    def _finish_banner_and_idle(self) -> bool:
        self.banner.hide_banner()
        self._return_to_ready()
        return False

    def _cancel_pending_polish(self) -> None:
        self._polish_gen += 1
        if self._active_polish_cancel is not None:
            self._active_polish_cancel.set()
            self._active_polish_cancel = None

    def _transcribe_loop(self) -> None:
        while not self.closed:
            try:
                pcm, target_window = self.segments.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                prefs = self.prefs.get()
                hotwords = prefs.get("hotwords", [])
                rules = prefs.get("correction_rules", [])
                llm_cfg = dict(prefs.get("llm_polish", {}))
                win_class = self.x11.window_class(target_window)
                now_ts = time.monotonic()
                if now_ts - self._last_thought_ts > 30.0:
                    self._thought_context.clear()
                prior_context = "\n".join(self._thought_context)[-600:]
                with self.asr_lock:
                    self.last_asr_activity = time.monotonic()
                    ctx = build_asr_context(hotwords, prior_context)
                    raw_text = self.asr.transcribe(pcm, context_text=ctx).strip()
                    self.asr_ready = True
                    self.last_asr_activity = time.monotonic()
                after_rules = apply_correction_rules(raw_text, rules)
                after_rules = apply_pinyin_hotwords(after_rules, hotwords)
                self._last_thought_ts = time.monotonic()
                if after_rules:
                    self._thought_context.append(after_rules)
                    while self._thought_context and sum(len(s) for s in self._thought_context) > 900:
                        self._thought_context.pop(0)
                if raw_text != after_rules:
                    print(f"[dictation] 规则纠错: {raw_text} -> {after_rules}", flush=True)
            except Exception as exc:
                print(f"[dictation] transcribe failed: {exc}", file=sys.stderr, flush=True)
                self.error_count += 1
                if self.session_active:
                    msg = f"某段识别失败：{exc}\n仍在继续聆听，可再按 Ctrl+Alt 结束"
                    GLib.idle_add(self._set_tooltip_safe, msg)
                self.segments.task_done()
                continue
            done = threading.Event()
            delivery: dict[str, object] = {}
            GLib.idle_add(self._deliver_segment, after_rules, target_window, done, delivery)
            done.wait(timeout=15)
            if not raw_text:
                continue
            if llm_cfg.get("enabled") and after_rules and delivery.get("pasted"):
                gen_id = int(delivery["gen_id"])
                cancel_event: threading.Event = delivery["cancel_event"]  # type: ignore[assignment]
                threading.Thread(
                    target=self._async_polish_and_replace,
                    args=(
                        gen_id,
                        cancel_event,
                        raw_text,
                        after_rules,
                        target_window,
                        win_class,
                        llm_cfg,
                        list(hotwords),
                        list(rules),
                        prior_context,
                    ),
                    name=f"dictation-llm-polish-{gen_id}",
                    daemon=True,
                ).start()
            else:
                append_history(raw_text, after_rules, after_rules, "off", 0, win_class)

    def _async_polish_and_replace(
        self,
        gen_id: int,
        cancel_event: threading.Event,
        raw_text: str,
        after_rules: str,
        target_window: int | None,
        win_class: str,
        llm_cfg: dict,
        hotwords: list[str],
        rules: list[dict],
        context_text: str = "",
    ) -> None:
        stop_watch = threading.Event()
        is_term = _is_terminal_window(win_class)
        if not is_term:
            threading.Thread(
                target=_watch_user_input,
                args=(cancel_event, stop_watch),
                name=f"dictation-input-watch-{gen_id}",
                daemon=True,
            ).start()
        t_llm = time.time()
        try:
            text_after, llm_status = self.polisher.polish(
                after_rules,
                llm_cfg,
                hotwords,
                app_context=win_class,
                context_text=context_text,
            )
            llm_ms = int((time.time() - t_llm) * 1000)
        except Exception as exc:
            stop_watch.set()
            print(f"[dictation] async LLM polish error: {exc}", file=sys.stderr, flush=True)
            append_history(raw_text, after_rules, after_rules, "error", 0, win_class)
            return
        stop_watch.set()

        final_text = after_rules
        if llm_status == "ok" and text_after:
            final_text = apply_correction_rules(text_after, rules)
            print(
                f"[dictation] LLM修正({llm_ms / 1000:.2f}s): {after_rules} -> {final_text}",
                flush=True,
            )
        else:
            print(
                f"[dictation] LLM修正未生效({llm_status})，保留原上屏文本",
                file=sys.stderr,
                flush=True,
            )
        append_history(raw_text, after_rules, final_text, llm_status, llm_ms, win_class)
        if self.closed or llm_status != "ok" or not final_text or final_text == after_rules:
            return
        if is_term:
            print("[dictation] 终端窗口跳过自动 Ctrl+Z 替换", flush=True)
            GLib.idle_add(self._set_tooltip_safe, f"AI 修正建议（终端未自动替换）：{final_text}")
            return
        if cancel_event.is_set() or gen_id != self._polish_gen:
            print("[dictation] 用户已操作或开始新输入，跳过自动替换", flush=True)
            GLib.idle_add(self._set_tooltip_safe, f"AI 修正建议（未覆盖）：{final_text}")
            return
        GLib.idle_add(
            self._apply_async_polish,
            gen_id,
            target_window,
            win_class,
            after_rules,
            final_text,
            cancel_event,
        )

    def _apply_async_polish(
        self,
        gen_id: int,
        target_window: int | None,
        win_class: str,
        after_rules: str,
        final_text: str,
        cancel_event: threading.Event,
    ) -> bool:
        if (
            self.closed
            or gen_id != self._polish_gen
            or cancel_event.is_set()
            or final_text == after_rules
            or _is_terminal_window(win_class)
            or self.x11.active_window() != target_window
        ):
            print("[dictation] 替换前校验未通过，保留原文本", flush=True)
            return False
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        previous_clipboard = clipboard.wait_for_text()
        clipboard.set_text(final_text, -1)
        clipboard.store()
        primary = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
        previous_primary = primary.wait_for_text()
        primary.set_text(final_text, -1)
        if not self.x11.undo():
            return False
        time.sleep(0.06)
        self.x11.paste(target_window, refocus=False)
        self.last_text = final_text
        self._active_polish_cancel = None
        GLib.timeout_add(
            900, self._restore_clipboards, final_text, previous_clipboard, previous_primary
        )
        self.bubble.set_tooltip_text("AI 已原地修正上一句")
        return False

    def _deliver_segment(
        self,
        text: str,
        target_window: int | None,
        done: threading.Event,
        delivery: dict[str, object] | None = None,
    ) -> bool:
        try:
            if text and not self.closed:
                self._cancel_pending_polish()
                cancel_event = threading.Event()
                self._active_polish_cancel = cancel_event
                pasted = self._paste_text(text, target_window)
                self.last_text = text
                self.delivered_count += 1
                if delivery is not None:
                    delivery["pasted"] = pasted
                    delivery["gen_id"] = self._polish_gen
                    delivery["cancel_event"] = cancel_event
        except Exception as exc:
            print(f"[dictation] paste failed: {exc}", file=sys.stderr, flush=True)
            self.error_count += 1
        finally:
            self.segments.task_done()
            if self.session_active and not self.closed:
                self.bubble.set_state("listening", f"已自动输入 {self.delivered_count} 段 · 静音3秒成段")
                self.banner.show_status("listening", self.delivered_count)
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

    def _paste_text(self, text: str, target_window: int | None) -> bool:
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        previous_clipboard = clipboard.wait_for_text()
        clipboard.set_text(text, -1)
        clipboard.store()
        primary = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
        previous_primary = primary.wait_for_text()
        primary.set_text(text, -1)
        pasted = self.x11.paste(target_window, refocus=True)
        GLib.timeout_add(900, self._restore_clipboards, text, previous_clipboard, previous_primary)
        return pasted

    @staticmethod
    def _restore_clipboards(
        pasted_text: str, previous_clipboard: str | None, previous_primary: str | None
    ) -> bool:
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        if clipboard.wait_for_text() == pasted_text:
            if previous_clipboard is None:
                clipboard.clear()
            else:
                clipboard.set_text(previous_clipboard, -1)
                clipboard.store()
        primary = Gtk.Clipboard.get(Gdk.SELECTION_PRIMARY)
        if primary.wait_for_text() == pasted_text:
            if previous_primary is None:
                primary.clear()
            else:
                primary.set_text(previous_primary, -1)
        return False

    def _return_to_ready(self) -> bool:
        if not self.session_active and self.bubble.state not in {"listening", "warming"}:
            self.bubble.set_state("idle")
        return False

    def show_menu(self, event) -> None:
        menu = Gtk.Menu()
        dev_label = "V100 GPU" if self.asr.device == "cuda" else "CPU"
        if self.asr_ready:
            status_text = "已就绪"
        elif self._asr_warming:
            status_text = "加载中"
        else:
            status_text = f"按需休眠（闲置{self.asr_idle_seconds}s释放显存）" if self.asr_idle_seconds > 0 else "未加载"
        state = Gtk.MenuItem(label=f"Qwen3-ASR ({dev_label}) · {status_text}")
        state.set_sensitive(False)
        menu.append(state)
        menu.append(Gtk.SeparatorMenuItem())
        hint = Gtk.MenuItem(label=f"按 {self.hotkey_label} 或点悬浮球 开始/结束")
        hint.set_sensitive(False)
        menu.append(hint)
        seg_hint = Gtk.MenuItem(label=f"静音 {self.silence_ms // 1000} 秒自动成段输入")
        seg_hint.set_sensitive(False)
        menu.append(seg_hint)
        repeat = Gtk.MenuItem(label="再次输入上次文字")
        repeat.set_sensitive(bool(self.last_text))
        repeat.connect("activate", lambda *_: self._repeat_last_text())
        menu.append(repeat)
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
        self._cancel_pending_polish()
        self.banner.hide_banner()
        self.recorder.close()
        self.asr.unload_model()
        self.asr.shutdown()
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
        choices=["cuda", "cpu"],
        default=os.getenv("DICTATION_ASR_DEVICE", "cuda"),
        help="ASR inference device (default: cuda, falls back to cpu on load failure)",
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
        help="silence duration in ms that ends a speech segment (default 3000)",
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
