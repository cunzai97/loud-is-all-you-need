from __future__ import annotations

import argparse
import uuid
import hashlib
from dictation_devices import MIN_FREE, discover_devices, eligible, policy as device_policy, worker_environment, resolve_python, available_ram_mib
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
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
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
    text_history_path,
)

import numpy as np
from dictation_final import recognize_final, pcm_stats, exception_reason
from dictation_capture import CaptureTape, Span, MAX_FRAMES, boosted, split_pcm
from dictation_batch import ordered_draft
from dictation_context import SessionReview, RollingPair, review_settings, run_pair_review, run_final_review, pair_safe
from dictation_batch import BatchSession, Piece as BatchPiece, Result as BatchResult, MAX_QUEUED as BATCH_MAX_QUEUED, join_text as join_batch_text
from dictation_draft import DraftRange
from dictation_preview import PreviewEnter
from dictation_clipboard import ClipboardGuard, GtkX11Clipboard, DELIVERY_TIMEOUT
from wake_word import WakeWordEngine, normalize_wake_settings, possible_stop_prefix, strip_trailing_stop_phrase


ROOT_DIR = Path(__file__).resolve().parents[2]
from slash_paths import DEFAULT_MODEL
SAMPLE_RATE = 16_000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * 2 * FRAME_MS // 1000
SILENCE_SEGMENT_MS = 1_200
MAX_SEGMENT_SECONDS = 25.0
FAILED_AUDIO_TTL = 120.0
FAILED_AUDIO_MAX_BYTES = 100 * SAMPLE_RATE * 2
FAILED_AUDIO_MAX_SEGMENTS = 6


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
XTEST.XTestFakeKeyEvent.argtypes = [
    ctypes.c_void_p,
    ctypes.c_uint,
    ctypes.c_int,
    ctypes.c_ulong,
]
XTEST.XTestFakeKeyEvent.restype = ctypes.c_int


if __name__ == "__main__":
    # This application uses X11 directly. Avoid probing other GTK backends
    # (and creating their runtime directories) during headless startup.
    os.environ.setdefault("GDK_BACKEND", "x11")

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo  # noqa: E402

from companion import Bubble, PetHooks, append_pet_menu
from dictation_banner import StatusBanner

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
        fd=os.open(self.path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        info=os.fstat(fd)
        import stat
        if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_nlink!=1:
            os.close(fd);raise RuntimeError("单实例锁文件权限或类型不安全")
        os.fchmod(fd,0o600)
        self.file=os.fdopen(fd,"r+",encoding="utf-8")

    def acquire(self) -> None:
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("语音输入悬浮球已经在运行") from exc
        self.file.seek(0);self.file.truncate()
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

    def press_enter(self, target: int | None, focus: int) -> bool:
        key = self._keycode(b"Return")
        keys = (ctypes.c_ubyte * 32)()
        if (not key or not target or not focus or not X11.XQueryKeymap(self.display, keys)
                or any(keys) or self.active_window() != target or self.focus() != focus):
            return False
        down = XTEST.XTestFakeKeyEvent(self.display, key, True, 0)
        up = XTEST.XTestFakeKeyEvent(self.display, key, False, 0)
        X11.XFlush(self.display)
        return bool(down and up)


@dataclass
class Session:
    target: int | None
    cancelled: threading.Event = field(default_factory=threading.Event)
    edited: threading.Event = field(default_factory=threading.Event)
    watch_stop: threading.Event = field(default_factory=threading.Event)
    context: str = ""
    title: str = ""
    focus: int = 0
    field_id: tuple[str, str] | None = None
    copy_on_block: bool = False
    clipboard_saved: bool = False
    draft: str = ""
    uncertain_delivery: bool = False
    recognized: list[str] = field(default_factory=list)
    # Definitely unattempted delivery only; uncertain and sent pieces stay
    # out of this suffix so an explicit recovery cannot duplicate a paste.
    unsent_parts: list[str] = field(default_factory=list)
    copied_draft: bool = False
    capture_outcome: str = ""
    training_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    training_started_at: float = field(default_factory=time.time)
    training_trim: dict[int, int] = field(default_factory=dict)
    training_ended: bool = False
    training_finished: bool = False
    training_pending: int = 0
    training_lock: threading.Lock = field(default_factory=threading.Lock)
    training_order: dict[int, int] = field(default_factory=dict)
    audio_spans: dict[int, Span] = field(default_factory=dict)
    missing_segments: set[int] = field(default_factory=set)
    silent_segments: set[int] = field(default_factory=set)
    late_edits: dict[int, str] = field(default_factory=dict)
    delivered_batches: tuple = ()
    delivered_text: str = ""
    pending_late_tickets: set[int] = field(default_factory=set)
    late_cancelled: threading.Event = field(default_factory=threading.Event)
    late_replace_pending: bool = False
    draft_range: DraftRange | None = None
    preview_waiting: bool = False
    preview_accepted: bool = False
    preview_grab: PreviewEnter | None = None
    dispatched_at: float = 0.0
    repair_results: tuple = ()
    recovered_segments: dict[int, str] = field(default_factory=dict)
    mic_interrupted: bool = False
    queued_at: dict[int, float] = field(default_factory=dict)
    segment_counter: int = 0
    segment_mode: str = "current"
    finish_enqueued: bool = False
    commit_claims: set[str] = field(default_factory=set)
    review_pending: bool = False
    watch_started: bool = False
    review: SessionReview = field(default_factory=SessionReview)
    pair: RollingPair = field(default_factory=RollingPair)
    batch: BatchSession | None = None
    batch_cfg: dict = field(default_factory=dict)
    batch_delivery: str = "session"
    batch_delivery_state: str = ""
    batch_delivery_reason: str = ""
    batch_stop_at: float = 0.0
    wake_stop_triggered: bool = False
    wake_stop_phrases: tuple[str, ...] = ()
    auto_enter: bool = False
    enter_blocked: bool = False
    segment_paste_confirmed: bool = False
    enter_status: str = ""

    def close_preview(self):
        if self.preview_grab is not None:
            self.preview_grab.close()
            self.preview_grab = None

    def close_draft_range(self):
        if self.draft_range is not None:
            self.draft_range.close()
            self.draft_range = None

    @property
    def enter_requested(self):
        return (self.auto_enter and self.wake_stop_triggered and not self.preview_accepted
                and self.batch_delivery != "copy")

    def batch_draft(self, results, *, repair=False):
        recovered = self.recovered_segments if repair else {}
        text = ordered_draft(results, self.segment_counter, self.missing_segments,
                             recovered, include_placeholders=repair)
        # A missing last clip must not turn the previous sentence into a command.
        if (self.wake_stop_triggered and
                (self.segment_counter not in self.missing_segments or self.segment_counter in recovered)):
            return strip_trailing_stop_phrase(text, self.wake_stop_phrases)
        return text

    def asr_prior(self):
        if self.batch is not None:
            return self.batch.get_prior()
        # Pending is heard already even though it has not been pasted.
        pending = self.pair.peek()
        return (self.context + ("\n" + pending.final if pending is not None else ""))[-600:]


@dataclass(frozen=True)
class PendingUtterance:
    pcm: bytes
    trim: int | None
    ordinal: int | None
    raw: str
    local: str
    final: str
    status: str
    polish_ms: int
    asr_ms: int
    win: str
    terms: tuple
    persist: bool
    work_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    queued_at: float = 0.0
    raw_ready_at: float = 0.0
    queue_wait_ms: int = 0
    asr_lock_wait_ms: int = 0


@dataclass(eq=False)
class FailedAudio:
    pcm: bytes
    session: Session
    reason: str
    timestamp: float = field(default_factory=time.monotonic)
    ordinal: int | None = None


@contextmanager
def _watch_paste_insertion(field_id, length):
    """Observe only insertion counts in the original accessible field."""
    if field_id is None:
        # Some X11 clients only expose a window. They still have to request
        # our payload on their own X11 connection after Shift+Insert.
        yield lambda: True
        return
    count = 0
    event_name = "object:text-changed:insert"
    stats = {"registered": False, "count": 0, "length": length, "other": []}

    def changed(event, *_):
        nonlocal count
        source = event.source
        if not source or not source.app:
            return
        key = (source.app.bus_name, source.path)
        if key == field_id:
            count += event.detail2
            stats["count"] = count
        elif source.path not in stats["other"] and len(stats["other"]) < 3:
            stats["other"].append(source.path)

    try:
        from gi.repository import Atspi
        listener = Atspi.EventListener.new(changed)
        registered = listener.register(event_name)
    except (ImportError, ValueError, GLib.Error):
        registered = False
    stats["registered"] = bool(registered)

    def inserted():
        return registered and count == length

    inserted.stats = stats
    try:
        yield inserted
    finally:
        if registered:
            try:
                listener.deregister(event_name)
            except GLib.Error:
                pass


class FieldFocus:
    """Optional AT-SPI focus identity for widgets sharing one X11 window.
    Never query widget names, text or selections.
    """
    event = "object:state-changed:focused"

    def __init__(self):
        self.current = None
        self.listener = None
        try:
            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi
            Atspi.init()
            listener = Atspi.EventListener.new(self._changed)
            if listener.register(self.event):
                self.listener = listener
        except (ImportError, ValueError, GLib.Error):
            pass  # X11 checks still work without accessibility support.

    def _changed(self, event, *_):
        source = event.source
        if not source or not source.app or not source.path:
            return
        identity = (source.app.bus_name, source.path)
        if event.detail1:
            self.current = identity
        elif identity == self.current:
            self.current = None

    def close(self):
        if self.listener:
            try:
                self.listener.deregister(self.event)
            except GLib.Error:
                pass
            self.listener = None


def _watch_requires_save(previous, current, record_groups=()):
    """A complete configured recording chord is not an intervening edit.

    Do not ignore its primary key when the required modifiers are absent.
    """
    newly = {key for key in range(256)
             if current[key >> 3] & (1 << (key & 7))
             and not previous[key >> 3] & (1 << (key & 7))}
    if not newly:
        return False
    chord_down = bool(record_groups) and all(
        any(current[key >> 3] & (1 << (key & 7)) for key in group)
        for group in record_groups
    )
    allowed = set().union(*record_groups) if record_groups else set()
    return not (chord_down and newly <= allowed)


def _watch_user_input(cancel_event: threading.Event, stop_event: threading.Event, record_groups=(), session=None) -> None:
    """Watch keyboard edits only. Mouse activity does not imply an edit.
    The active window and X11 focus are checked again at actual dispatch.
    """
    display = X11.XOpenDisplay(None)
    if not display:
        return
    try:
        # Ignore our own paste keys, including modifier releases from the stop chord.
        ignore = [
            X11.XKeysymToKeycode(display, X11.XStringToKeysym(k))
            for k in (b"Shift_L", b"Shift_R", b"Insert", b"Control_L", b"Control_R", b"Alt_L", b"Alt_R")
        ]
        baseline = (ctypes.c_ubyte * 32)()
        X11.XQueryKeymap(display, baseline)
        for key in ignore:
            baseline[key >> 3] |= 1 << (key & 7)
        baseline_bytes = bytes(baseline)
        current = (ctypes.c_ubyte * 32)()
        while not stop_event.is_set() and not cancel_event.is_set():
            X11.XQueryKeymap(display, current)
            physical = bytes(current)
            chord_down = record_groups if record_groups and all(
                any(physical[key >> 3] & (1 << (key & 7)) for key in group)
                for group in record_groups
            ) else ()
            for key in ignore:
                current[key >> 3] |= 1 << (key & 7)
            grab = session.preview_grab if session else None
            if grab is not None and not any(physical[k >> 3] & (1 << (k & 7)) for k in ignore):
                for k in grab.codes:
                    current[k >> 3] &= ~(1 << (k & 7))
            cur_bytes = bytes(current)
            # Trigger on any newly pressed key compared to baseline.
            if _watch_requires_save(baseline_bytes, cur_bytes, chord_down):
                cancel_event.set()
                return
            # Keep already observed recording chord keys in the baseline until
            # release, otherwise a modifier's earlier release looks like typing.
            baseline_bytes = cur_bytes
            stop_event.wait(0.010)
    finally:
        X11.XCloseDisplay(display)


class HotkeyListener:
    """One non-grabbing XQueryKeymap poll loop for recording and history copies."""
    def __init__(self, callback: Callable[[], None], spec: str = "ctrl+alt", cancel=None, locked=False) -> None:
        self.callback,self.cancel=callback,cancel
        self.default_spec=spec
        self.locked=locked
        self.spec=spec
        self.record_label=spec
        self.history_callback=None
        self.thread=None
        self.running=threading.Event()
        self._history_lock=threading.Lock()
        self._history_labels=("", "", "", "")
        self._history_groups=((), (), (), ())
        self._record_groups=()
        self._release_record=False
        self._history_gen=0

    @property
    def history_labels(self):
        with self._history_lock:return self._history_labels

    def validate_all(self, record, values):
        from dictation_history_hotkeys import validate_all
        if self.locked:record=self.default_spec
        display=X11.XOpenDisplay(None)
        if not display:raise ValueError("无法读取当前 X11 键盘布局")
        try:
            def resolve(name):
                return int(X11.XKeysymToKeycode(display,X11.XStringToKeysym(name.encode("ascii"))))
            return validate_all(record,values,resolve,resolve("Escape"))
        finally:X11.XCloseDisplay(display)

    def validate_history(self, values):
        config=self.validate_all(self.record_label,values)
        return config[3],config[4]

    def configure(self, record, values):
        label,groups,release,labels,bindings=self.validate_all(record,values)
        with self._history_lock:
            old=(self.record_label,self._record_groups,self._release_record,self._history_labels,self._history_groups)
            if (label,groups,release,labels,bindings)!=old:
                self.record_label,self._record_groups,self._release_record=label,groups,release
                self._history_labels,self._history_groups=labels,bindings
                self.spec=label.lower()
                self._history_gen+=1
        return label,labels

    def configure_history(self, values):
        return self.configure(self.record_label,values)[1]

    def _invoke_history(self,index,generation):
        with self._history_lock:
            active=generation==self._history_gen
        if active and self.history_callback:self.history_callback(index)
        return False

    def _invoke_record(self,generation):
        with self._history_lock:
            active=generation==self._history_gen
        if active:self.callback()
        return False

    def start(self):
        self.thread=threading.Thread(target=self._run,name="dictation-hotkey",daemon=True)
        self.thread.start()

    def _run(self):
        from dictation_history_hotkeys import Chords
        display=X11.XOpenDisplay(None)
        if not display:return
        keys=(ctypes.c_ubyte*32)()
        escape=X11.XKeysymToKeycode(display,X11.XStringToKeysym(b"Escape"))
        state=Chords()
        generation=-1
        escaped=False
        self.running.set()
        try:
            while True:
                X11.XQueryKeymap(display,keys)
                with self._history_lock:
                    current=self._history_gen
                    groups=(self._record_groups,*self._history_groups)
                    release=self._release_record
                if generation!=current:
                    generation=current
                    state.configure(groups,(0,) if release else ())
                pressed={code for code in range(8,256) if (keys[code>>3]>>(code&7))&1}
                if self.cancel and escape and escape in pressed and not escaped:
                    GLib.idle_add(self.cancel)
                escaped=bool(escape and escape in pressed)
                for slot in state.feed(pressed):
                    if slot==0:GLib.idle_add(self._invoke_record,generation)
                    else:GLib.idle_add(self._invoke_history,slot-1,generation)
                time.sleep(.02)
        finally:X11.XCloseDisplay(display)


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
        self.pre_roll_prior: deque[bool] = deque(maxlen=40)
        self.last_emitted_prior_bytes = 0
        self.last_trimmed_frames = 0
        self.recent: deque[bool] = deque(maxlen=5)
        self.reset()

    def reset(self) -> None:
        self.frames = bytearray()
        self.in_voice = False
        self.silence_ms = 0
        self.pre_roll.clear()
        self.pre_roll_voice.clear()
        self.pre_roll_prior.clear()
        self._frames_prior_bytes = 0
        self.recent.clear()
        self._continuation = False
        self._weak_onset = False
        self._weak_voice_count = 0

    def feed(self, chunk: bytes, voice: bool) -> bytes | None:
        self.pre_roll.append(chunk)
        self.pre_roll_voice.append(voice)
        self.pre_roll_prior.append(False)
        if self._continuation and len(self.pre_roll) >= 25 and not self.in_voice:
            self._continuation = False
        if not self.in_voice:
            self.recent.append(voice)
            confirmed = sum(self.recent) >= 3
            short = self._continuation and len(self.recent) >= 2 and all(list(self.recent)[-2:])
            if confirmed or short:
                self.in_voice = True
                self._weak_onset = not confirmed
                self._weak_voice_count = 2 if short else 0
                self.silence_ms = 0
                self.frames = bytearray(b"".join(self.pre_roll))
                self._frames_prior_bytes = sum(len(c) for c, prior in
                    zip(self.pre_roll, self.pre_roll_prior) if prior)
            return None
        if self._weak_onset and voice:
            self._weak_voice_count += 1
            if self._weak_voice_count >= 3:
                self._weak_onset = False
        self.frames.extend(chunk)
        self.silence_ms = 0 if voice else self.silence_ms + FRAME_MS
        if self.silence_ms >= self.silence_limit_ms or len(self.frames) >= self.max_bytes:
            pcm = self._emit(trim_keep_ms=600)
            # Never feed already committed frames into the next segment.
            self.reset()
            self._continuation = bool(pcm)
            return pcm
        return None

    def _emit(self, trim_keep_ms: int = 0, final: bool = False) -> bytes:
        self.last_emitted_prior_bytes = 0
        self.last_trimmed_frames = 0
        if self.in_voice and (len(self.frames) >= self.min_bytes or final):
            # An unconfirmed two-frame continuation is permitted only at manual
            # finalization, not as a stand-alone automatic segment.
            if self._weak_onset and not final:
                return b""
            pcm = bytes(self.frames)
            # Final/manual stop preserves captured weak syllables even if VAD
            # missed them. Duration is bounded by automatic segmentation.
            if not final and self.silence_ms > trim_keep_ms:
                trim = min(
                    len(pcm) // 2 * 2, int((self.silence_ms - trim_keep_ms) / 1000 * SAMPLE_RATE * 2)
                )
                pcm = pcm[: len(pcm) - trim]
                self.last_trimmed_frames = trim // FRAME_BYTES
            self.last_emitted_prior_bytes = min(len(pcm), self._frames_prior_bytes)
            return pcm
        if not self.in_voice and sum(self.pre_roll_voice) >= 3:
            voices = list(self.pre_roll_voice)
            first_voice = next((i for i, v in enumerate(voices) if v), None)
            preroll_frames = list(self.pre_roll)
            start = max(0, (first_voice or 0) - 12)
            preroll = b"".join(preroll_frames[start:])
            if len(preroll) >= self.min_bytes:
                self.last_emitted_prior_bytes = sum(len(c) for c, prior in
                    zip(preroll_frames[start:], list(self.pre_roll_prior)[start:]) if prior)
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
        self._tape = CaptureTape()
        self._replay = None
        self._reconnects = 0
        self._capture_frames = 0
        self._capture_voice_frames = 0
        self._capture_segments = 0
        self.on_idle_frame: Callable[[bytes], None] | None = None
        self.on_active_frame: Callable[[bytes], None] | None = None
        self.last_voice_at = 0.0
        self.capture_started_at = 0.0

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

    def start(self, target_window: Session | None = None, *, seed_preroll: bool = True) -> None:
        with self._lock:
            if self._capturing:
                return
            self.ensure_running()
            if not self.running:
                raise RuntimeError("parec 未能启动")
            self.target_window = target_window
            self.segmenter.reset()
            if seed_preroll:
                seed = [(chunk, voice) for seq, chunk, voice in self._ring if seq > self._session_end_seq]
                for chunk, voice in seed[-self.SEED_FRAMES :]:
                    self.segmenter.pre_roll.append(chunk)
                    self.segmenter.pre_roll_voice.append(False)
                    self.segmenter.pre_roll_prior.append(True)
            now = time.monotonic()
            self.voice_started = False
            self.last_voice_at = 0.0
            self.capture_started_at = now
            self._tape = CaptureTape()
            self._reconnects = 0
            self._capture_frames = self._capture_voice_frames = self._capture_segments = 0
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
        last_data = time.monotonic()
        while not stop_event.is_set():
            try:
                ready, _, _ = select.select([fd], [], [], 0.5)
            except OSError:
                break
            if not ready:
                # parec sends frames continuously, including digital silence.
                if self._capturing and time.monotonic() - last_data >= 2.0:
                    break
                continue
            try:
                data = os.read(fd, FRAME_BYTES * 4)
            except OSError:
                break
            if not data:
                break
            last_data = time.monotonic()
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
            if self.process is not process or self._closed or stop_event.is_set():
                return
            self.process = None
            self._ring.clear()
            session = self.target_window if self._capturing else None
            if isinstance(session, Session):
                session.mic_interrupted = True
            print("[dictation] 麦克风流意外断开", flush=True)
        if process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=1)
            except ProcessLookupError:
                pass
        while session is not None and not stop_event.wait(.2):
            with self._lock:
                if (not self._capturing or self.target_window is not session or self._closed
                        or self.process is not None or self._reconnects >= 3):
                    return
                self._reconnects += 1
                try:
                    self.ensure_running()
                    return
                except OSError:
                    print("[dictation] 麦克风重新连接失败", flush=True)

    def _handle_frame(self, chunk: bytes, voice: bool, level: float) -> None:
        idle_cb = None
        active_cb = None
        with self._lock:
            self.level = level
            self._seq += 1
            self._ring.append((self._seq, chunk, voice))
            if self._capturing and not self._closed:
                self._capture_frames += 1
                if voice:
                    self._capture_voice_frames += 1
                    self.last_voice_at = time.monotonic()
                self._tape.append(chunk)
                segment = self.segmenter.feed(chunk, voice)
                if segment:
                    self._queue_segment(segment)
                elif not self.segmenter.in_voice and self._tape.end - self._tape.cursor >= MAX_FRAMES + self.SEED_FRAMES:
                    # Leave the entire pre-roll for a future normal onset.
                    for pcm, span in self._tape.gaps_until(self._tape.end - self.SEED_FRAMES):
                        self._queue_pcm(pcm, span, 0)
                active_cb = self.on_active_frame
            elif not self._closed:
                idle_cb = self.on_idle_frame
        if active_cb is not None:
            active_cb(chunk)
        elif idle_cb is not None:
            idle_cb(chunk)

    def _queue_segment(self, segment):
        prior = self.segmenter.last_emitted_prior_bytes
        for pcm, span in self._tape.accept(segment, prior, self.segmenter.last_trimmed_frames):
            self._queue_pcm(pcm, span, 0 if span.rescued else prior)

    def _queue_pcm(self, pcm, span, prior):
        self.voice_started = True
        self._capture_segments += 1
        self.cut_id += 1
        if isinstance(self.target_window, Session):
            with self.target_window.training_lock:
                self.target_window.training_trim[id(pcm)] = prior
                self.target_window.audio_spans[id(pcm)] = span
                self.target_window.segment_counter += 1
                self.target_window.training_order[id(pcm)] = self.target_window.segment_counter
                self.target_window.queued_at[id(pcm)] = time.monotonic()
                self.target_window.training_pending += 1
        self.out_queue.put((pcm, self.target_window))

    def replay(self, clear=False):
        with self._lock:
            if self._replay:
                until, session, tape = self._replay
                if clear or time.monotonic() >= until or session.cancelled.is_set():
                    self._replay = None
                else:
                    return tape

    def preview(self):
        with self._lock:
            if self._capturing and self.segmenter.in_voice and self.segmenter.silence_ms < 300:
                return self.cut_id, bytes(self.segmenter.frames)
        return self.cut_id, b""

    def stop_session(self, discard: bool = False):
        with self._lock:
            self._session_end_seq = self._seq
            if not self._capturing:
                self.segmenter.reset()
                if discard:
                    self.replay()
                return None
            self._capturing = False
            tail = b"" if discard else self.segmenter.flush(final=True)
            self.segmenter.reset()
            self.cut_id += 1
            if tail:
                self._queue_segment(tail)
            tape, self._tape = self._tape, CaptureTape()
            if not discard:
                for pcm, span in tape.gaps_until(tape.end):
                    self._queue_pcm(pcm, span, 0)
                if tape.pcm and isinstance(self.target_window, Session):
                    self._replay = (time.monotonic()+FAILED_AUDIO_TTL, self.target_window, tape)
            fallback = b"" if discard or self._capture_segments else tape.pcm
            report = {"captured_ms": self._capture_frames * FRAME_MS,
                      "vad_voice_ms": self._capture_voice_frames * FRAME_MS,
                      "queued_segments": self._capture_segments,
                      "submitted_ms": tape.submitted * FRAME_MS,
                      "rescued_segments": tape.rescued,
                      "replay_start_ms": tape.base * FRAME_MS,
                      "reconnects": self._reconnects,
                      "stream_running": self.running,
                      "fallback_ms": len(fallback) * 1000 // (2 * SAMPLE_RATE),
                      "discarded": bool(discard)}
            return fallback, report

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
            self._tape = CaptureTape()
            self._replay = None
            self._ring.clear()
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
        self.placement_note = ""
        self.device_policy=device_policy()
        self._active_policy=None
        self._standby = None
        self._gpu=None
        self.corpus_root=None
        self.corpus_mount=None

    def _weights_mib(self):
        try:
            from dictation_model_config import local_asr_directory
            _,variant,size=local_asr_directory(self.model_path,details=True)
            return variant,(size+(1<<20)-1)//(1<<20)
        except (OSError,ValueError,TypeError):
            return "1.7B",4096

    def _vram_threshold(self,device):
        variant,size=self._weights_mib()
        p=self.device_policy
        base=4096 if variant=="0.6B" else MIN_FREE.get(device,6144)
        return max(base,p["min_free_mib"],size+p["reserve_mib"]+p["extra_mib"])

    def _gpu_free(self,target):
        same=[g for g in eligible(self._preferred_device,self.device_policy,discover_devices())
              if g.id==target.id and g.pci==target.pci and g.backend==target.backend and g.selector==target.selector]
        return same[0].free_mib if len(same)==1 else 0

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

    def _worker_key(self, gpu):
        return (self.model_path, self.corpus_root, self.corpus_mount, dict(self.device_policy),
                (gpu.backend, gpu.id, gpu.pci, gpu.selector, gpu.arch) if gpu else "cpu")

    def _spawn_worker(self, gpu, standby=False):
        from dictation_model_config import local_asr_directory
        local_asr_directory(self.model_path)
        python = resolve_python(self.device_policy)
        if not python.is_file() or not os.access(python, os.X_OK):
            raise RuntimeError("ASR Python 解释器不可用，请在计算设备设置中指定已安装环境")
        environment = worker_environment(gpu.backend if gpu else "cpu", self.model_path, self.port,
                                         self.instance, gpu, self.device_policy, python,
                                         self.corpus_root, self.corpus_mount)
        logs = ROOT_DIR / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        args = [str(python), "-m", "workers.asr_hf"]
        if standby:
            args.append("--standby")
        with (logs / "dictation-asr.log").open("ab", buffering=0) as log:
            if self._closed:
                raise RuntimeError("听写已退出")
            return subprocess.Popen(args, cwd=ROOT_DIR, env=environment,
                                    stdin=subprocess.PIPE if standby else subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def prepare_standby(self):
        # Idle process only imports libraries and prepares the CPU tokenizer.
        # No GPU context, model weights, listening socket or audio until activated.
        if (self._closed or self.process or self._standby or available_ram_mib() < 4096
                or os.getenv("DICTATION_ASR_STANDBY", "1") == "0"):
            return
        inventory = discover_devices() if self._preferred_device != "cpu" else []
        candidates = eligible(self._preferred_device, self.device_policy, inventory)
        target = next((g for g in candidates if g.free_mib >= self._vram_threshold(g.backend)), None)
        key = self._worker_key(target)
        process = self._spawn_worker(target, standby=True)
        self._standby = (key, process)
        if self._closed:
            self._discard_standby()

    def _discard_standby(self):
        if self._standby:
            _, process = self._standby
            self._standby = None
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def _start_worker(self) -> None:
        if self._standby:
            key, process = self._standby
            if key == self._worker_key(self._gpu) and process.poll() is None:
                try:
                    process.stdin.write(b"1")
                    process.stdin.close()
                    self.process = process
                    self._standby = None
                    return
                except BrokenPipeError:
                    pass
            self._discard_standby()
        self.process = self._spawn_worker(self._gpu)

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
            and (self.device=="cpu" or (self._gpu is not None and info.get("gpu_id")==self._gpu.id
                                          and info.get("gpu_pci")==self._gpu.pci
                                          and info.get("gpu_selector_bound") is True))
        )

    def ensure_ready(self, *, new_session=False) -> dict:
        if self._closed:raise RuntimeError("听写已退出")
        if new_session:self._failed.clear()
        health=self.health() if self.process else None
        matched=self._matches(health)
        if matched and not new_session:return health
        resident=(self._gpu.id if self._gpu else "cpu") if matched and self._active_policy==self.device_policy else None
        self.placement_note=""
        inv=discover_devices() if self._preferred_device!="cpu" else []
        proposed=eligible(self._preferred_device,self.device_policy,inv)
        options=[]
        for gpu in proposed:
            threshold=self.device_policy["reserve_mib"] if gpu.id==resident else self._vram_threshold(gpu.backend)
            if gpu.free_mib>=threshold:options.append(gpu)
            else:print(f"[dictation] {gpu.backend} {gpu.pci} 空闲 {gpu.free_mib} MiB < {threshold} MiB，跳过",flush=True)
        options.append(None)
        for target in options:
            if self._closed:break
            device=target.backend if target else "cpu"
            identity=target.id if target else "cpu"
            if identity in self._failed and target:continue
            if identity==resident and self._matches(health):
                if device=="cpu" and self._preferred_device!="cpu":
                    self.placement_note="GPU 显存不足或设备不可用，继续使用 CPU"
                return health
            if self.process is not None:
                self.shutdown()
            self.device=device
            self._gpu=target
            try:
                if target and self._gpu_free(target)<self._vram_threshold(device):
                    raise RuntimeError("目标物理卡显存不足、被屏蔽或不可核实，拒绝启动")
                if not target:
                    _,size=self._weights_mib()
                    if available_ram_mib()<2*size+1024:
                        raise RuntimeError("CPU 可用内存不足以保守加载 FP32 模型")
                start = time.monotonic()
                self._start_worker()
                limit=time.monotonic()+45
                while time.monotonic()<limit and not self._closed:
                    if self.process is None or self.process.poll() is not None:raise RuntimeError("ASR 启动失败，请检查端口和日志")
                    health=self.health()
                    if health:
                        if not self._owned(health):raise RuntimeError(f"端口 {self.port} 已被其他服务使用，拒绝接管")
                        break
                    time.sleep(.15)
                else:raise RuntimeError("ASR 启动超时或取消")
                if health.get("backend")!=device or (target and (health.get("gpu_id")!=target.id or health.get("gpu_pci")!=target.pci)):
                    raise RuntimeError("设备或物理卡身份不匹配")
                if target and self._gpu_free(target)<self._vram_threshold(device):
                    raise RuntimeError("加载前目标物理显卡余量不足")
                before_load = time.monotonic()
                loaded=self._load("cpu" if not target else "cuda")
                if not self._matches(loaded):raise RuntimeError("模型或物理设备校验失败")
                if target and self._gpu_free(target)<self.device_policy["reserve_mib"]:
                    raise RuntimeError("加载后目标物理显卡余量不足，释放听写模型")
                self._active_policy=dict(self.device_policy)
                if not target and self._preferred_device!="cpu":self.placement_note="GPU 显存不足、设备不可用或加载失败，已回退 CPU"
                print(f"[dictation] ASR READY {device} {loaded.get('gpu_name','')} pid={loaded['pid']} "
                      f"startup_ms={int((before_load-start)*1000)} load_ms={int((time.monotonic()-before_load)*1000)}",
                      flush=True)
                return loaded
            except Exception as exc:
                self.shutdown();self._failed.add(identity)
                if device=="cpu" or "拒绝接管" in str(exc):raise
                print(f"[dictation] {device} {target.pci} 不可用，尝试下一物理设备：{exc}",flush=True)
        raise RuntimeError("听写服务已关闭")

    def _load(self, device: str) -> dict:
        payload = json.dumps(
            {"model_dir": str(self.model_path), "device": device}, ensure_ascii=False
        ).encode("utf-8")
        return self._request("POST", "/load", payload, "application/json", timeout=600)

    def warm_decode(self):
        return self._request("POST", "/warmup", timeout=30)

    def transcribe(self, pcm16: bytes, context_text: str = "") -> str:
        while True:
            self.ensure_ready()
            try:
                return self._decode(pcm16, context_text)
            except (RuntimeError, OSError) as exc:
                if self.device == "cpu" or self._closed or "ASR_TRUNCATED" in str(exc):
                    raise
                self._failed.add(self._gpu.id if self._gpu else self.device)
                print(f"[dictation] {self.device} 转写异常，保留音频重试：{exception_reason(exc)}", flush=True)
                self.shutdown()

    def retry_final(self, pcm16: bytes) -> str:
        """Retry locally. Only replace a child we know has exited."""
        if not self._closed and self.process is not None and self.process.poll() is not None:
            self.ensure_ready()
        if self._closed or not self._matches(self.health()):
            raise RuntimeError("ASR retry worker unavailable")
        return self._decode(pcm16, "", timeout=15)

    def _decode(self, pcm16: bytes, context_text: str, preview=False, timeout=180) -> str:
        audio = np.frombuffer(pcm16, dtype="<i2").astype("<f4") / 32768.0
        extra = {"X-ASR-Preview": "1"} if preview else {}
        if context_text:
            extra["X-ASR-Context"] = urllib.parse.quote(context_text[-380:])
        result = self._request(
            "POST",
            "/transcribe",
            audio.astype("<f4", copy=False).tobytes(),
            "application/octet-stream",
            timeout=timeout,
            extra_headers=extra,
        )
        text = result.get("text")
        if not isinstance(text, str):
            raise ValueError("invalid ASR text response")
        return text.strip()

    def shutdown(self) -> None:
        process, self.process = self.process, None
        try:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        except Exception:
            # Preserve the owned process handle if termination failed.
            if self.process is None:
                self.process = process
            raise
        self._discard_standby()
        self.device = self._preferred_device
        self._gpu=None
        self._active_policy=None

    def close(self):
        self._closed = True
        self.shutdown()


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
        hotkey_locked: bool = False,
        model_locked: bool = False,
        recording_locks: tuple = (),
    ) -> None:
        self.silence_ms = silence_ms
        self._recording_defaults = {"silence_ms": silence_ms, "drain_ms": 650,
                                    "asr_idle_seconds": asr_idle_seconds, "asr_device": device,
                                    "asr_model_path":str(model_path.expanduser().resolve()),"asr_model_locked":model_locked,"locks":recording_locks}
        self._asr_model_pref_seen=None
        self._requested_asr_model=model_path.expanduser().resolve()
        self._model_warning=""
        self.drain_ms = 650
        self.asr_idle_seconds = max(0, asr_idle_seconds)
        self.prefs = PrefsStore(prefs_path)
        self.polisher = LLMPolisher()
        self.hotkey_label = hotkey.upper().replace("CTRL", "Ctrl").replace("ALT", "Alt")
        self.x11 = X11Controller()
        self.field_focus = FieldFocus()
        self.asr = ASRClient(model_path, port, device)
        self.segments: queue.Queue[tuple[bytes, Session]] = queue.Queue()
        self.recorder = AudioRecorder(self.segments, silence_ms)
        self._wake_session = False
        self._wake_silence_stop_ms = 30000
        self._wake_no_speech_ms = 30000
        self._wake_stop_phrases: tuple[str, ...] = ("好了小鱼",)
        self.wake = WakeWordEngine(
            self._on_wake_trigger_bg,
            on_stop_trigger=self._on_wake_stop_bg,
            on_status=self._on_wake_status_bg,
        )
        self.recorder.on_idle_frame = self.wake.feed_pcm
        self.recorder.on_active_frame = lambda chunk: self.wake.feed_pcm(chunk, active=True)
        self.bubble = Bubble(
            PetHooks(on_menu=self.show_menu, on_move=self.save_companion_position,
                     on_close=self.quit, level=lambda: self.recorder.level),
            hotkey_label=lambda: self.hotkey_label,
        )
        self.hotkey = HotkeyListener(self._on_hotkey, hotkey, self.cancel_recording, locked=hotkey_locked)
        self.hotkey.history_callback = self._copy_history_shortcut
        self._history_pref_seen = None
        self._hotkey_warning = ""
        self._sync_history_hotkeys()
        self.target_window: int | None = None
        self.last_text = ""
        self._last_text_batch = False
        self.asr_ready = False
        self._asr_warming = False
        self._asr_unloading = False
        self._settings_open = False
        self.last_asr_activity = 0.0
        self.closed = False
        self.session_active = False
        self.delivered_count = 0
        self.error_count = 0
        self._failed_audio: list[FailedAudio] = []
        self._recovered_text = ""
        self._recovery_inflight = False
        self._recovery_cancel = threading.Event()
        self.asr_lock = threading.Lock()
        self.session = Session(None)
        self._recent_sessions = deque(maxlen=4)
        self._clipboard_guard = None
        self.pending_text = ""
        self._preview_inflight = False
        self._preview_key = None
        self._polish_slots = threading.BoundedSemaphore(2)
        self._init_batch_runtime()
        self._stop_lock = threading.RLock()
        self._pending_stop_gen = 0
        self._pending_stop_active = False
        GLib.timeout_add(600, self._maybe_preview)
        self._apply_recording_settings()
        self.asr.model_path = self._requested_asr_model
        from dictation_learning import Learner
        # Learning data stays local and private, separate from all live settings.
        # Use evidence-based ordering directly rather than requiring the legacy 1235/1240 server.
        self.learner = Learner(
            self.prefs.path.parent / "data" / "dictation-learning" / "state.json",
            text_history_path(), self.prefs,
            lambda: not self.closed and not self._asr_busy() and not self._asr_unloading
            and not self._batch_finalizing(),
            ranker=None)
        from dictation_training_data import Collector,Dataset,dataset_from_config,StorageError
        try:
            self.corpus=Collector(dataset_from_config(self.prefs.get().get("corpus"),self.prefs.path.parent))
        except (StorageError,OSError,TypeError,ValueError) as exc:
            self.corpus=Collector(Dataset(),config_error=str(exc))
        self.asr.corpus_root=str(self.corpus.data.root) if not self.corpus.config_error else ""
        self.asr.corpus_mount=str(self.corpus.data.mount or "") if not self.corpus.config_error else ""
        self.banner = StatusBanner(self)
        GLib.timeout_add(350, self.banner._follow)

    def start(self) -> None:
        files = [f"src/loud_dictation/{name}" for name in ("dictation.py", "dictation_final.py", "dictation_settings.py", "dictation_devices.py", "dictation_polish.py", "dictation_learning.py", "dictation_learning_ui.py", "dictation_training_data.py", "dictation_training_ui.py", "dictation_menu_preview.py", "dictation_history_hotkeys.py", "dictation_model_config.py", "dictation_endpoint_ui.py", "dictation_clipboard.py", "dictation_device_ui.py", "dictation_corpus_storage_ui.py", "dictation_context.py", "dictation_batch.py", "dictation_capture.py", "dictation_prelabel.py")] + ["workers/asr_hf.py", "workers/asr_decode.py", "workers/asr_personal_adapter.py"]
        files.extend(["src/loud_dictation/slash_paths.py", "src/loud_dictation/wake_word.py", "src/loud_dictation/dictation_companion_ui.py", "src/loud_dictation/companion/__init__.py", "src/loud_dictation/companion/pack.py", "src/loud_dictation/companion/bubble.py",
                      "src/loud_dictation/dictation_banner.py", "src/loud_dictation/dictation_draft.py",
                      "src/loud_dictation/dictation_preview.py"])
        files.extend(f"modules/desktop_pet/loud_pet/{name}" for name in
                     ("__init__.py", "pack.py", "window.py", "menu.py", "appearance.py"))
        build = hashlib.sha256(b"".join((ROOT_DIR / f).read_bytes() for f in files)).hexdigest()[:12]
        print(f"[dictation] build={build} pid={os.getpid()} mode={self.asr.device}", flush=True)
        self.bubble.apply_companion_settings(self.prefs.get().get("companion"))
        self._sync_wake_settings()
        self.bubble.show_all()
        self.hotkey.start()
        try:
            self.recorder.ensure_running()
        except Exception as exc:
            print(
                f"[dictation] 常驻麦克风预启动失败（按键时会重试）：{exc}", file=sys.stderr, flush=True
            )
        threading.Thread(target=self._transcribe_loop, name="dictation-asr-loop", daemon=True).start()
        threading.Thread(target=self._batch_polish_loop, name="dictation-batch-polish", daemon=True).start()
        self.bubble.set_state(
            "idle",
            f"语音输入已就绪（按需唤醒）· 按 {self.hotkey_label} 启动 ASR 并开始说话",
        )
        GLib.timeout_add_seconds(10, self._check_asr_idle)
        GLib.timeout_add_seconds(60, self._check_learning)
        self._prepare_idle_asr()

    def _prepare_idle_asr(self):
        def prepare():
            with self.asr_lock:
                if self.closed or self._asr_busy():
                    return
                try:
                    self.asr.prepare_standby()
                except Exception as exc:
                    print(f"[dictation] ASR 预导入不可用，按需启动 {type(exc).__name__}", flush=True)
        threading.Thread(target=prepare, name="dictation-asr-import", daemon=True).start()

    def _check_learning(self):
        if self.closed:
            return False
        if not self._settings_open and time.monotonic() - self.last_asr_activity >= 60:
            self.learner.launch()
        return True

    def _local_asr_hints(self, terms, session):
        learner = getattr(self, "learner", None)
        context = session.asr_prior() if getattr(session, "batch", None) is not None else session.context
        return learner.store.hints(terms, context, session.title) if learner else terms[:6]

    def _warm_asr(self) -> None:
        with self.asr_lock:
            if self.closed:
                self._asr_warming = False
                return
            try:
                started = time.monotonic()
                info = self.asr.ensure_ready(new_session=True)
            except Exception as exc:
                self._asr_warming = False
                self.asr_ready = False
                GLib.idle_add(self._set_error, f"ASR 加载失败：{exc}")
                return
            self.asr_ready = True
            # Only spend time on a synthetic pass while the user is speaking.
            # If STOP or a real segment won the race, decode that directly.
            if (info.get("backend") in ("rocm", "cuda") and not info.get("decode_warm")
                    and self.session_active and not self.closed and not self.session.cancelled.is_set()
                    and not self.segments.unfinished_tasks):
                loaded = time.monotonic()
                try:
                    if self.asr.warm_decode().get("warmed"):
                        self._log_asr_event("decode_warm", {}, load_ms=int((loaded - started) * 1000),
                                            warm_ms=int((time.monotonic() - loaded) * 1000),
                                            recording=self.session_active)
                except Exception as exc:
                    # A speculative pass must never discard a real recording.
                    self._log_asr_event("warmup_skipped", {}, reason=type(exc).__name__)
            self.last_asr_activity = time.monotonic()
            self._asr_warming = False
        placement=getattr(self.asr,"placement_note","")
        if placement:GLib.idle_add(self._show_placement,placement)
        GLib.idle_add(self._set_idle)

    def _show_placement(self,note):
        if self.session_active and not self.closed:self.bubble.set_state("listening",note)
        return False

    def _asr_busy(self) -> bool:
        with self._stop_lock:
            return bool(self.session_active or self._asr_warming
                        or self._pending_stop_active or getattr(self, "_preview_inflight", False)
                        or getattr(self, "_recovery_inflight", False)
                        or self.segments.unfinished_tasks or not self.segments.empty())

    def _check_asr_idle(self) -> bool:
        if self.closed:
            return False
        self._prune_failed_audio()
        self.recorder.replay()  # expire the last explicit recording even if idle
        if self._asr_busy() or self._asr_unloading or self._settings_open:
            return True
        self._apply_recording_settings()
        self._sync_history_hotkeys()
        self._sync_wake_settings()
        # Active capture reconnects in the reader. An idle EOF otherwise
        # leaves KWS without audio until somebody presses the record key.
        if self.wake.enabled and not self.recorder.running:
            self.wake.set_mode("paused")
            try:
                self.recorder.ensure_running()
            except OSError as exc:
                print(f"[dictation] 唤醒麦克风重连失败：{exc}", flush=True)
            else:
                self._sync_wake_pause()
        if (self.asr_idle_seconds > 0 and (self.asr_ready or self.asr.process is not None)
                and self.last_asr_activity > 0.0
                and time.monotonic() - self.last_asr_activity >= self.asr_idle_seconds):
            self._request_asr_unload(manual=False)
        return True

    def _request_asr_unload(self, manual=True) -> bool:
        # Set the gate synchronously on GTK's main thread before dispatching work.
        if self.closed or self._asr_busy() or self._asr_unloading or self._settings_open:
            return False
        if not (self.asr_ready or self.asr.process is not None):
            return False
        self._asr_unloading = True
        self.bubble.set_state("processing", "正在卸载听写 ASR，释放显存…")
        threading.Thread(target=self._unload_asr_if_idle, args=(manual,),
                         name="dictation-asr-unload", daemon=True).start()
        return True

    def _unload_asr_if_idle(self, manual=False) -> None:
        error = None
        unloaded = False
        # Same lock as model loading, final decoding and preview. Never interrupt them.
        if self.asr_lock.acquire(blocking=False):
            try:
                if (not self.closed and not self._asr_busy()
                        and (manual or (self.asr_idle_seconds > 0
                                        and self.last_asr_activity > 0.0
                                        and time.monotonic() - self.last_asr_activity >= self.asr_idle_seconds))
                        and (self.asr_ready or self.asr.process is not None)):
                    self.asr.shutdown()
                    self.asr_ready = False
                    unloaded = True
                    print("[dictation] ASR 专用进程已卸载", flush=True)
            except Exception as exc:
                error = str(exc)
            finally:
                self.asr_lock.release()
        GLib.idle_add(self._on_asr_unload_finished, unloaded, error)
        if unloaded and not manual:
            self._prepare_idle_asr()

    def _on_asr_unload_finished(self, unloaded, error):
        self._asr_unloading = False
        if self.closed or self.session_active:
            return False
        if error:
            self._set_error(f"ASR 卸载失败：{error}")
        elif unloaded:
            self.bubble.set_state("idle", " · ".join(filter(None, [
                f"听写 ASR 已卸载 · 按 {self.hotkey_label} 按需加载", self._pending_detail()])))
        else:
            self.bubble.set_state("idle", " · ".join(filter(None, ["当前繁忙，未卸载 ASR", self._pending_detail()])))
        self._sync_wake_pause()
        return False

    def _recording_settings(self):
        from dictation_settings import recording_settings
        return recording_settings(self.prefs.get(), self._recording_defaults)

    def _apply_recording_settings(self):
        # Only called at construction or between sessions (never mutate a live VAD).
        cfg = self._recording_settings()
        self.silence_ms = cfg["silence_ms"]
        self.drain_ms = cfg["drain_ms"]
        self.asr_idle_seconds = cfg["asr_idle_seconds"]
        with self.recorder._lock:
            self.recorder.silence_ms = self.silence_ms
            self.recorder.segmenter.silence_limit_ms = self.silence_ms
        self.asr._preferred_device = cfg["asr_device"]
        self.asr.device_policy=device_policy(self.prefs.get().get("device_policy",{}))
        defaults=self._recording_defaults
        if "asr_model_path" in defaults:
            p=self.prefs.get().get("recording",{})
            requested=defaults["asr_model_path"] if defaults.get("asr_model_locked") else p.get("asr_model_path") or defaults["asr_model_path"]
            variant=None if defaults.get("asr_model_locked") else p.get("asr_model_variant")
            pair=(requested,variant)
            if pair!=getattr(self,"_asr_model_pref_seen",None):
                self._asr_model_pref_seen=pair
                try:
                    from dictation_model_config import local_asr_directory
                    self._requested_asr_model=Path(local_asr_directory(requested,variant))
                    self._model_warning=""
                except (OSError,TypeError,ValueError) as exc:
                    self._model_warning="模型目录未生效："+str(exc)

    def _sync_history_hotkeys(self):
        hotkey=getattr(self,"hotkey",None)
        if not hotkey or not getattr(self,"prefs",None):return
        p=self.prefs.get()
        record=hotkey.default_spec if hotkey.locked else p.get("record_hotkey",hotkey.default_spec)
        requested=p.get("history_hotkeys",["","","",""])
        pair=(record,requested)
        if pair==getattr(self,"_history_pref_seen",None):return
        self._history_pref_seen=pair
        try:
            label,_=hotkey.configure(record,requested)
            self.hotkey_label=label
            self._hotkey_warning=""
        except (TypeError,ValueError) as exc:
            self._hotkey_warning="快捷键未生效："+str(exc)
            # A corrupt advanced edit never replaces the last working binding.
            # At startup only, try the known default with history disabled.
            if not hotkey._record_groups:
                try:
                    label,_=hotkey.configure(hotkey.default_spec,["","","",""])
                    self.hotkey_label=label
                except (TypeError,ValueError):
                    self.hotkey_label="录音快捷键"

    def _show_settings(self):
        if self._asr_busy() or self._batch_finalizing() or self._asr_unloading or self._settings_open:
            return
        from dictation_settings import SettingsDialog
        self._settings_open = True
        try:
            dialog = SettingsDialog(self.bubble, self.prefs, self._recording_defaults, self.learner,
                                    getattr(self, 'corpus', None), getattr(self, 'hotkey', None))
            try:
                if dialog.edit():
                    self._apply_recording_settings()
                    self._sync_history_hotkeys()
                    if hasattr(self.bubble, "apply_companion_settings"):
                        self.bubble.apply_companion_settings(self.prefs.get().get("companion"))
                    self._sync_wake_settings()
                    if getattr(self,"corpus",None) and getattr(self,"asr",None):
                        self.asr.corpus_root=str(self.corpus.data.root) if not self.corpus.config_error else ""
                        self.asr.corpus_mount=str(self.corpus.data.mount or "") if not self.corpus.config_error else ""
            finally:
                dialog.destroy()
        finally:
            self._settings_open = False
            self._sync_wake_pause()

    def _set_idle(self) -> bool:
        if not self.session_active and self.bubble.state in {"warming", "success", "error"}:
            self.bubble.set_state("idle", self._pending_detail())
        self._sync_wake_pause()
        return False

    def save_companion_position(self, x: int, y: int) -> None:
        if getattr(self, "prefs", None) is None:
            return
        try:
            self.prefs.update_settings({"companion": {"pos_x": int(x), "pos_y": int(y)}})
        except Exception:
            pass

    def _sync_wake_settings(self) -> None:
        wake = getattr(self, "wake", None)
        prefs = getattr(self, "prefs", None)
        if wake is None or prefs is None:
            return
        cfg = normalize_wake_settings(prefs.get().get("wake_word"))
        self._wake_silence_stop_ms = cfg["silence_stop_ms"]
        self._wake_no_speech_ms = cfg["no_speech_timeout_ms"]
        self._wake_stop_phrases = tuple(cfg["stop_phrases"])
        wake.configure(cfg)
        self._sync_wake_pause()

    def _sync_wake_pause(self) -> None:
        wake = getattr(self, "wake", None)
        if wake is None:
            return
        blocked = bool(
            self.closed
            or getattr(self, "_pending_stop_active", False)
            or getattr(self, "_asr_unloading", False)
            or getattr(self, "_settings_open", False)
            or getattr(self, "_recovery_inflight", False)
        )
        if blocked:
            mode = "paused"
        elif self.session_active:
            mode = "stop" if getattr(self, "_wake_session", False) else "paused"
        else:
            mode = "wake"
        wake.set_mode(mode)
        bubble = getattr(self, "bubble", None)
        if bubble is not None and hasattr(bubble, "set_wake_status"):
            bubble.set_wake_status(
                wake.armed,
                wake.primary_phrase if wake.armed else "",
                wake.primary_stop_phrase if wake.armed else "",
            )

    def _on_wake_status_bg(self, _status: str, _detail: str) -> None:
        if not self.closed:
            GLib.idle_add(self._refresh_wake_badge)

    def _refresh_wake_badge(self) -> bool:
        wake = getattr(self, "wake", None)
        bubble = getattr(self, "bubble", None)
        if wake is not None and bubble is not None and hasattr(bubble, "set_wake_status"):
            bubble.set_wake_status(
                wake.armed,
                wake.primary_phrase if wake.armed else "",
                wake.primary_stop_phrase if wake.armed else "",
            )
        return False

    def _on_wake_trigger_bg(self, phrase: str) -> None:
        if not self.closed:
            GLib.idle_add(self._on_wake_triggered, phrase)

    def _on_wake_stop_bg(self, phrase: str) -> None:
        if not self.closed:
            GLib.idle_add(self._on_wake_stop_triggered, phrase, self.session)

    def _on_wake_stop_triggered(self, phrase: str, source: Session | None = None) -> bool:
        if (self.closed or not self.session_active or not self._wake_session
                or (source is not None and source is not self.session)):
            return False
        self.session.wake_stop_triggered = True
        self.session.wake_stop_phrases = (phrase,)
        print(f"[dictation] 语音结束词触发：{phrase}", flush=True)
        self.stop_recording(drain_ms=0)
        return False

    def _on_wake_triggered(self, phrase: str) -> bool:
        if (
            self.closed
            or self.session_active
            or self._pending_stop_active
            or self._asr_unloading
            or self._settings_open
            or getattr(self, "_recovery_inflight", False)
        ):
            return False
        print(f"[dictation] 语音唤醒触发：{phrase}", flush=True)
        self.start_recording(via_wake=True, wake_phrase=phrase)
        return False

    def _check_wake_autotimeout(self, session) -> bool:
        if (
            self.closed
            or not self.session_active
            or not self._wake_session
            or session is not self.session
            or session.cancelled.is_set()
        ):
            return False
        now = time.monotonic()
        with self.recorder._lock:
            started_at = getattr(self.recorder, "capture_started_at", now)
            last_voice_at = getattr(self.recorder, "last_voice_at", 0.0)
            has_voice = bool(self.recorder._capture_voice_frames > 0 or self.recorder.voice_started)
        if has_voice and last_voice_at > 0.0:
            if (now - last_voice_at) * 1000.0 >= self._wake_silence_stop_ms:
                print("[dictation] 唤醒听写停顿完成，自动结束", flush=True)
                self.stop_recording()
                return False
        elif (now - started_at) * 1000.0 >= self._wake_no_speech_ms:
            print("[dictation] 唤醒后无人说话，自动取消", flush=True)
            self.cancel_recording()
            return False
        return True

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

    def start_recording(self, *, via_wake: bool = False, wake_phrase: str = "") -> None:
        if self._asr_unloading or self._settings_open or getattr(self, "_recovery_inflight", False):
            return
        if not self._asr_busy():
            self._apply_recording_settings()
            if hasattr(self,"_requested_asr_model"):
                self.asr.model_path=self._requested_asr_model
        with self._stop_lock:
            if self.session_active:
                return
            if self._pending_stop_active:
                self._pending_stop_active = False
                self._pending_stop_gen += 1
                self._collect_capture_report(self.session, self.recorder.stop_session())
                self._queue_session_finish(self.session)
        self.session.watch_stop.set()
        self.session.close_preview()
        self.session.close_draft_range()
        if self.session.review_pending:
            self.session.review.invalidate()
        self.last_asr_activity = time.monotonic()
        self.delivered_count = 0
        self.error_count = 0
        self.target_window = self.x11.active_window()
        prefs = self.prefs.get()
        llm_cfg = prefs.get("llm_polish", {})
        mode = ("batch" if llm_cfg.get("segment_mode") == "batch" else
                "pair" if llm_cfg.get("enabled") and llm_cfg.get("segment_mode") == "pair" else "current")
        self.session = Session(self.target_window, focus=self.x11.focus(), segment_mode=mode,
                               field_id=getattr(getattr(self, "field_focus", None), "current", None))
        if mode == "batch":
            self.session.batch = BatchSession(llm_cfg.get("batch_chars", 160))
            self.session.batch_cfg = llm_cfg
            delivery = llm_cfg.get("batch_delivery")
            self.session.batch_delivery = delivery if delivery in ("copy", "paste", "preview") else "session"
            self._batch_register(self.session)
        self._preview_key = None
        stop_hint = self._wake_stop_phrases[0] if getattr(self, "_wake_stop_phrases", ()) else ""
        if via_wake:
            self.session.wake_stop_phrases = self._wake_stop_phrases
            self.session.auto_enter = (llm_cfg.get("enabled") is True
                                       and normalize_wake_settings(prefs.get("wake_word"))["auto_enter"])
            tail = f"（说“{stop_hint}”结束）" if stop_hint else ""
            self.banner.preview = f"{wake_phrase or '小鱼'}在呢 · 请开始说话{tail}"
        else:
            self.banner.preview = ""
        self._wake_session = bool(via_wake)
        self.session_active = True
        self._sync_wake_pause()
        if getattr(self, "learner", None):
            self.learner.cancel()  # Recording always wins; never wait for model work.
        try:
            if getattr(self, "corpus", None):
                self.corpus.begin(self.session)
            if via_wake:
                self.recorder.start(self.session, seed_preroll=False)
            else:
                self.recorder.start(self.session)
        except Exception as exc:
            if getattr(self, "corpus", None):
                self.corpus.cancel(self.session)
            self.session_active = False
            self._wake_session = False
            self._sync_wake_pause()
            self._cancel_batch(self.session)
            self._set_error(f"无法打开麦克风：{exc}")
            return
        if not self._asr_warming:
            self._asr_warming = True
            self.bubble.set_state("listening", "已开始录音，正在检查可用设备…")
            threading.Thread(target=self._warm_asr, name="dictation-asr-wakeup", daemon=True).start()
        else:
            self.bubble.set_state("listening")
        self.session.title = self.x11.title(self.target_window)
        # Cover edits during recording as well as the wait after STOP.
        self._start_input_watch(self.session)
        self.banner.show_status("listening", 0)
        if mode != "batch":
            self._prewarm_llm_in_background()
        if via_wake:
            wake_cfg = normalize_wake_settings(self.prefs.get().get("wake_word"))
            if wake_cfg["play_sound"]:
                self._play_sound("start.wav")
            GLib.timeout_add(250, self._check_wake_autotimeout, self.session)
        elif self.prefs.get().get("play_start_sound", False):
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
            if getattr(self, "_recovery_inflight", False):
                self._recovery_cancel.set()
                self._failed_audio.clear()
                self.recorder.replay(clear=True)
                self.bubble.set_state("idle", "已取消重试，已清除缓存音频")
                return
            # A paste-first session can still have a replacement queued after
            # the ASR queue and the corpus writer have finished. Keep its draft.
            session = self.session
            session.close_preview()
            session.close_draft_range()
            if ((session.batch_delivery_state == "attempted" or session.copy_on_block)
                    and (session.pending_late_tickets or session.late_replace_pending)):
                session.late_cancelled.set()
                session.watch_stop.set()
                self._finish_banner_and_idle(session)
                return
            had_pending_stop = self._pending_stop_active
            self._pending_stop_gen += 1
            self._pending_stop_active = False
            if (not self.session_active and not had_pending_stop and not self.segments.unfinished_tasks
                    and not self.session.review_pending and not self._batch_finalizing(self.session)):
                return
            self.session_active = False
            self._wake_session = False
            self.session.cancelled.set()
            self.session.review.invalidate()
            self._cancel_batch(self.session)
            pending = self.session.pair.discard()
            if pending is not None and pending.trim is not None:
                self._maybe_finish_training_session(self.session, consumed=True)
            if getattr(self, "corpus", None):
                self.corpus.cancel(self.session)
            self.session.watch_stop.set()
            self._failed_audio = [x for x in self._failed_audio if x.session is not self.session]
            self.recorder.stop_session(discard=True)
        self.banner.hide_banner()
        self.bubble.set_state("idle", "已取消剩余听写")
        self._sync_wake_pause()

    def _start_input_watch(self, session):
        if session.watch_started:
            return
        session.watch_started = True
        groups = getattr(getattr(self, "hotkey", None), "_record_groups", ())
        threading.Thread(
            target=_watch_user_input, args=(session.edited, session.watch_stop, groups, session),
            name="dictation-watch", daemon=True,
        ).start()

    def stop_recording(self, drain_ms: int | None = None) -> None:
        if drain_ms is None:
            drain_ms = self.drain_ms
        with self._stop_lock:
            if not self.session_active:
                return
            self.session_active = False
            self._wake_session = False
            if self.session.batch is not None:
                self.session.batch_stop_at = time.monotonic()
            self._pending_stop_gen += 1
            gen = self._pending_stop_gen
            self._pending_stop_active = True
        self._sync_wake_pause()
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
            session = self.session
            self._collect_capture_report(session, self.recorder.stop_session())
            self._queue_session_finish(session)
        self._play_sound("end.wav")
        if self.segments.unfinished_tasks > 0 and not self.session_active:
            GLib.idle_add(self._set_processing_ui_safe, session)
        else:
            GLib.idle_add(self._refresh_wake_after_drain)

    def _collect_capture_report(self, session, captured):
        if not captured:
            return
        pcm, report = captured
        if session.cancelled.is_set() or report["discarded"] or self.closed:
            return
        if not report["stream_running"] or session.mic_interrupted:
            session.mic_interrupted = True
            session.review.mark_incomplete()
            session.capture_outcome = "mic_interrupted"
        if not report["queued_segments"]:
            if not report["captured_ms"]:
                session.capture_outcome = "no_mic_frames"
                self._remember_failed_audio(session, b"", "no_mic_frames")
            elif not np.frombuffer(pcm, "<i2").any():
                session.capture_outcome = "no_sound"
            else:
                session.capture_outcome = "vad_no_segment"
                # Long sessions stay available through the complete replay
                # action. Do not submit an oversized request to the worker.
                self._remember_failed_audio(session, bytes(pcm) if len(pcm) <= MAX_FRAMES*FRAME_BYTES
                                            else b"", "vad_no_segment")
        self._log_asr_event(session.capture_outcome or "capture_complete", report)

    def _refresh_wake_after_drain(self) -> bool:
        self._sync_wake_pause()
        return False

    def _set_processing_ui_safe(self, session) -> bool:
        if (session is self.session and not self.session_active and not self.closed
                and not session.cancelled.is_set() and not session.preview_waiting
                and not session.batch_delivery_state):
            self.bubble.set_state("processing")
            self.banner.show_status("processing")
        return False

    def _maybe_finish_training_session(self,session,*,ended=False,consumed=False):
        with session.training_lock:
            if ended:session.training_ended=True
            if consumed:session.training_pending=max(0,session.training_pending-1)
            ready=session.training_ended and session.training_pending==0 and not session.training_finished
            if ready:session.training_finished=True
        if ready and getattr(self,"corpus",None):
            self.corpus.finish(session)

    def _end_training_session(self,session):
        self._maybe_finish_training_session(session,ended=True)

    def _queue_session_finish(self, session):
        # Recorder.stop_session has enqueued its last PCM. Put the terminator
        # after it, before any new session starts; do not join a global queue.
        with session.training_lock:
            if session.finish_enqueued:
                return
            session.finish_enqueued = True
            if session.batch is not None and not session.batch_stop_at:
                session.batch_stop_at = time.monotonic()
        self.segments.put((None, session))

    def _finish_transcribed_session(self, session):
        if session.batch is not None:
            # Publish the final job before another worker can claim the draft.
            with session.batch.lock:
                for job in session.batch.seal():
                    self._enqueue_batch_job(session, job)
                self._maybe_complete_batch(session)
            return
        pending = session.pair.flush()
        if pending is not None:
            if session.cancelled.is_set() or self.closed:
                if pending.trim is not None:
                    self._maybe_finish_training_session(session, consumed=True)
            else:
                # A one-segment utterance did not have a neighbor. Give it
                # the existing single-segment budget; errors retain its raw text.
                if pending.status == "awaiting_pair" and session is self.session:
                    try:
                        cfg = self.prefs.get()["llm_polish"]
                        text, status, ms = self._polish_once(session, pending.final, cfg, pending.terms, pending.win)
                        pending = replace(pending, final=text, status=status, polish_ms=ms)
                    except Exception:
                        pending = replace(pending, status="failed")
                self._commit_utterance(session, pending)
        self._end_training_session(session)
        if not session.enter_requested:
            session.watch_stop.set()
        GLib.idle_add(self._on_session_finished, session)
        if self.closed or session.cancelled.is_set() or session is not self.session or self.session_active:
            return
        cfg = self.prefs.get()["llm_polish"]
        if not review_settings(cfg).final_review:
            return
        session.review_pending = True

        def review():
            try:
                status = run_final_review(
                    session.review, self.polisher, cfg, self._polish_slots,
                    cancelled=lambda: self.closed or session.cancelled.is_set() or session is not self.session,
                )
                print(f"[dictation] 整段复核 status={status}（仅手动复制）", flush=True)
                if status == "ok":
                    GLib.idle_add(self._review_ready, session)
            finally:
                session.review_pending = False

        threading.Thread(target=review, name="dictation-session-review", daemon=True).start()

    def _review_ready(self, session):
        if session is self.session and not self.closed and not self.session_active and not session.cancelled.is_set():
            self._set_tooltip_safe("整段复核候选已准备 · 右键复制并核对（不会自动替换）")
        return False

    def _on_session_finished(self, session):
        if session.batch is None and session.enter_requested:
            self._try_auto_enter(session, session.segment_paste_confirmed and bool(session.recognized))
            session.watch_stop.set()
        if (
            self.session_active
            or self.closed
            or session is not self.session
            or session.cancelled.is_set()
        ):
            return False
        # The initial delivery is settled. Don't wait for a notification
        # timeout or late polishing to start listening for the next wake.
        self._sync_wake_pause()
        self.banner.preview = ""
        if session.batch is not None and session.batch_delivery_state in ("sent", "attempted", "saved", "uncertain"):
            state = session.batch_delivery_state
            messages = {
                "sent": "本次文稿已尝试输入，请核对",
                "attempted": "本次文稿已一次尝试输入，请核对",
                "saved": "本次文稿未自动输入 · 右键复制本次待送达部分",
                "uncertain": "本次文稿输入未确认 · 核对后再决定是否手动粘贴",
            }
            msg = messages[state]
            if state == "attempted" and session.preview_accepted:
                msg = "已采用本地稿 · 未自动回车"
            elif state == "attempted" and session.enter_requested:
                msg = "已粘贴润色稿并按回车" if session.enter_status == "sent" else "未自动回车 · 请核对输入框"
            if state == "saved":
                why = {
                    "intervening_input": "检测到键盘输入",
                    "active_window_changed": "窗口已切换",
                    "focus_changed": "输入焦点已切换",
                    "clipboard_protected": "剪贴板保护",
                    "clipboard_changed": "剪贴板已变化",
                    "clipboard_payload_unverified": "剪贴板校验失败",
                    "batch_copy_only": "仅复制模式",
                }.get(session.batch_delivery_reason, "未能自动粘贴")
                labels = getattr(getattr(self, "hotkey", None), "history_labels", ())
                shortcut = labels[0] if labels else ""
                how = f"按 {shortcut} 复制" if shortcut else "右键复制待送达部分"
                msg = (f"{why} · 已复制到剪贴板，可直接粘贴" if session.clipboard_saved
                       else f"{why} · 已暂存 {len(session.draft)} 字 · {how}")
            if self.error_count:
                msg += f" · {self.error_count} 段未识别，右键可重试"
            if session.mic_interrupted:
                msg += " · 麦克风曾断开，可能漏音"
            self.banner.preview = msg
            # XTest attempts and normal manual retention are not verified
            # successes or recognition errors; present a neutral outcome.
            warning = self.error_count or session.mic_interrupted
            polishing = (
                not warning
                and state == "attempted"
                and session.batch_delivery == "paste"
                and (session.pending_late_tickets or session.late_replace_pending)
                and not session.late_cancelled.is_set()
                and not session.edited.is_set()
            )
            self.banner.show_status("error" if warning else "notice", 0)
            if polishing:
                self.banner.preview = "已贴本地稿 · 润色中…"
                self.bubble.set_state("polishing", "已贴本地稿 · 润色中…")
            else:
                self.bubble.set_state("error" if warning else "saved" if state == "saved" else "idle", msg)
                GLib.timeout_add(5500 if state == "saved" or warning else 2200, self._finish_banner_and_idle, session)
            return False
        if session.draft or self.pending_text or self.error_count or session.capture_outcome == "no_sound" or session.mic_interrupted:
            if session.uncertain_delivery:
                msg = "有粘贴未确认 · 请核对目标窗口，右键复制本次全文；不要重复输入"
                if self.pending_text:
                    msg += " · 后续未发送文字可单独取回"
            elif session.mic_interrupted:
                msg = "麦克风曾断开，可能漏音 · 请检查输入设备"
            elif self.error_count:
                retained = sum(x.session is session for x in self._prune_failed_audio())
                if session.capture_outcome == "no_mic_frames":
                    msg = "未采集到声音帧 · 请检查麦克风"
                elif session.capture_outcome == "vad_no_segment":
                    msg = "未切出语音段"
                    msg += " · 右键重新识别上次录音（仅内存2分钟）"
                else:
                    msg = f"{self.error_count} 段识别未完成"
                    msg += f" · 右键重试 {retained} 段（仅内存2分钟）" if retained else " · 请查看日志"
                if self.pending_text:
                    msg += " · 另有待取回文字"
            elif session.clipboard_saved:
                msg = "未自动输入的文字已复制到剪贴板，可直接粘贴"
            elif self.pending_text:
                msg = "有未自动输入的文字 · 右键复制待取回文字"
            elif session.capture_outcome == "no_sound":
                msg = "没有检测到声音 · 请确认麦克风"
            else:
                msg = "本次有未自动输入的文字"
            self.banner.preview = msg
            self.banner.show_status("error")
            self.bubble.set_state("error", msg)
        elif session.enter_requested and session.recognized:
            msg = "已粘贴润色稿并按回车" if session.enter_status == "sent" else "未自动回车 · 请核对输入框"
            self.banner.preview = msg
            self.banner.show_status("notice")
            self.bubble.set_state("idle", msg)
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
        if session.preview_waiting or session.batch_delivery_state:
            return False
        if cut is not None and (not self.session_active or cut != self.recorder.cut_id):
            return False
        heading = "实时预览 · 结束后一次输入" if session.batch is not None else "听写预览"
        self.banner.preview = " · ".join((heading, text.replace("\n", " ")[-36:])) if text else ""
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
                # Speculative display uses the same short hints as final decoding.
                # No model reload, network polishing or history.
                prefs = self.prefs.get()
                prior = session.asr_prior()
                terms = select_terms(prefs, self.x11.window_class(session.target),
                                     prior, session.title)
                text = self.asr._decode(pcm, build_asr_context(self._local_asr_hints(terms, session), prior[-120:]),
                                        preview=True)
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
            limit = min(8.0, max(0.0, float(cfg.get("wait_ms", 1600)) / 1000))
        except (ValueError, TypeError):
            limit = 1.6
        if not limit or not self._polish_slots.acquire(blocking=False):
            return text, "skipped", 0
        started = time.monotonic()
        deadline = started + limit

        def cancelled():
            return self.closed or session.cancelled.is_set() or session is not self.session

        result = queue.Queue(maxsize=1)
        context = session.review.recent(review_settings(cfg).context_chars)

        def run():
            try:
                result.put(
                    self.polisher.polish(text, cfg, terms, app_context=win_class, context_text=context,
                                         deadline=deadline, cancelled=cancelled)
                )
            except Exception as exc:
                result.put((text, type(exc).__name__))
            finally:
                self._polish_slots.release()

        try:
            threading.Thread(target=run, name="dictation-polish", daemon=True).start()
        except RuntimeError:
            self._polish_slots.release()
            return text, "failed", 0
        while True:
            remaining = deadline - time.monotonic()
            if cancelled() or remaining <= 0:
                return text, "cancelled" if cancelled() else "timeout", int((time.monotonic() - started) * 1000)
            try:
                final, status = result.get(timeout=min(.05, remaining))
                break
            except queue.Empty:
                continue
        if cancelled() or time.monotonic() >= deadline:
            final, status = text, "cancelled" if cancelled() else "timeout"
        if status != "ok" or not isinstance(final, str) or not final.strip() or not safe_polish(text, final):
            if status == "ok":
                status = "guarded"
            final = text
        return final, status, int((time.monotonic() - started) * 1000)

    @staticmethod
    def _log_asr_event(outcome: str, stats: dict, **fields) -> None:
        print("[dictation] ASR final " + json.dumps(
            {"outcome": outcome, **stats, **fields}, ensure_ascii=False), flush=True)

    def _prune_failed_audio(self):
        # Short-lived memory only. Includes no audio from successful/cancelled segments.
        with self._stop_lock:
            now = time.monotonic()
            self._failed_audio = [x for x in getattr(self, "_failed_audio", [])
                                  if now - x.timestamp < FAILED_AUDIO_TTL and not x.session.cancelled.is_set()]
            return tuple(self._failed_audio)

    def _remember_failed_audio(self, session, pcm, reason, ordinal=None):
        with self._stop_lock:
            if self.closed or session.cancelled.is_set():
                return False
            if session is self.session:
                self.error_count += 1
            if ordinal is not None:
                session.missing_segments.add(ordinal)
            self._prune_failed_audio()
            if pcm and not len(pcm) % 2 and len(pcm) <= FAILED_AUDIO_MAX_BYTES and not pcm_stats(pcm)["digital_silence"]:
                self._failed_audio.append(FailedAudio(pcm, session, reason, ordinal=ordinal))
                while (len(self._failed_audio) > FAILED_AUDIO_MAX_SEGMENTS
                       or sum(len(x.pcm) for x in self._failed_audio) > FAILED_AUDIO_MAX_BYTES):
                    self._failed_audio.pop(0)
                return True
            return False

    def _retry_failed_audio(self):
        # Explicit menu action only. Recover into separate copyable text, never
        # paste out of order or invoke the text polisher (may use remote APIs).
        if self.closed or self._asr_busy() or self._asr_unloading or self._settings_open:
            return False
        entries = self._prune_failed_audio()
        if not entries:
            return False
        self._recovery_cancel.clear()
        self._recovery_inflight = True
        self.bubble.set_state("processing", "正在本地重试未识别音频…")
        threading.Thread(target=self._recover_failed_audio, args=(entries,),
                         name="dictation-recover", daemon=True).start()
        return True

    def _retry_last_recording(self):
        if (self.closed or self._asr_busy() or self._batch_finalizing()
                or self._asr_unloading or self._settings_open):
            return False
        tape = self.recorder.replay()
        if not tape:
            self._set_tooltip_safe("录音缓存已过期")
            return False
        self._recovery_cancel.clear()
        self._recovery_inflight = True
        self.bubble.set_state("processing", "正在本机重新识别录音 · Esc 取消")
        threading.Thread(target=self._decode_recording, args=(tape,),
                         name="dictation-full-replay", daemon=True).start()
        return True

    def _decode_recording(self, tape):
        # A second opinion on the *continuous* PCM, independent of primary
        # segmentation, vocabulary, external editing, corpus and automatic paste.
        parts = []
        completed = False
        has_text = False
        try:
            with self.asr_lock:
                if self.closed or self._recovery_cancel.is_set():
                    return
                self.asr.ensure_ready()
                self.asr_ready = True
                for i, pcm in enumerate(split_pcm(tape.pcm), 1):
                    if self.closed or self._recovery_cancel.is_set():
                        return
                    if not np.frombuffer(pcm, "<i2").any():
                        continue
                    try:
                        text = self.asr.retry_final(boosted(pcm)).strip()
                        if text and not echoes_terms(text, []):
                            parts.append(text)
                            has_text = True
                        else:
                            parts.append(f"【第{i}段无文字】")
                    except Exception as exc:
                        self._log_asr_event("replay_"+exception_reason(exc), {}, segment=i)
                        parts.append(f"【第{i}段未识别】")
                    self.last_asr_activity = time.monotonic()
                completed = has_text
        except Exception as exc:
            self._log_asr_event("replay_"+exception_reason(exc), {})
        finally:
            GLib.idle_add(self._finish_replay, join_batch_text(parts) if completed else "", bool(tape.base))

    def _finish_replay(self, text, partial):
        self._recovery_inflight = False
        if self.closed or self._recovery_cancel.is_set():
            return False
        if text:
            self._recovered_text = ("【仅含最近一小时】" if partial else "") + text
            self.bubble.set_state("success", "本地重识别完成 · 右键复制恢复文字")
        else:
            self.bubble.set_state("error", "未取得新文字，原结果仍可复制")
        return False

    def _recover_failed_audio(self, entries):
        recovered = []
        try:
            with self.asr_lock:
                if not self.closed and not self._recovery_cancel.is_set():
                    self.asr.ensure_ready()
                    self.asr_ready = True
                    self.last_asr_activity = time.monotonic()
                for item in entries:
                    if self.closed or self._recovery_cancel.is_set():
                        break
                    if item not in self._prune_failed_audio():
                        continue
                    try:
                        raw = self.asr.retry_final(item.pcm).strip()
                        if raw and not echoes_terms(raw, []):
                            corrected = normalize_dictation(apply_correction_rules(raw,
                                self.prefs.get().get("correction_rules", [])))
                            if corrected:
                                recovered.append((item, corrected))
                        self._log_asr_event("manual_recovered" if recovered and recovered[-1][0] is item else "manual_empty_or_echo",
                                            pcm_stats(item.pcm))
                    except Exception as exc:
                        self._log_asr_event("manual_" + exception_reason(exc), pcm_stats(item.pcm))
                    self.last_asr_activity = time.monotonic()
        except Exception as exc:
            self._log_asr_event("manual_" + exception_reason(exc), {})
        finally:
            GLib.idle_add(self._finish_audio_recovery, recovered)

    def _finish_audio_recovery(self, recovered):
        with self._stop_lock:
            self._recovery_inflight = False
            if self.closed:
                return False
            if self._recovery_cancel.is_set():
                self.bubble.set_state("idle", "已取消重试")
                return False
            self._prune_failed_audio()
            texts = []
            repaired = {}
            for item, text in recovered:
                if item in self._failed_audio and not item.session.cancelled.is_set():
                    self._failed_audio.remove(item)
                    if item.ordinal and item.session.batch is not None:
                        item.session.recovered_segments[item.ordinal] = text
                        repaired[item.session.training_id] = item.session
                    elif item.session.wake_stop_triggered and item.ordinal == item.session.segment_counter:
                        cleaned = strip_trailing_stop_phrase(text, item.session.wake_stop_phrases)
                        if cleaned:
                            texts.append(cleaned)
                    else:
                        texts.append(text)
            for session in repaired.values():
                texts.append(session.batch_draft(session.repair_results, repair=True))
            self._prune_failed_audio()
            if texts:
                self._recovered_text = "\n".join(texts)
                self.bubble.set_state("success", f"恢复 {len(texts)} 段 · 右键复制恢复文字（请核对顺序）")
            else:
                self.bubble.set_state("error", "重试未得到文字 · 右键查看仍保留的音频")
        return False

    def _clear_failed_audio(self):
        with self._stop_lock:
            self._recovery_cancel.set()
            self._failed_audio.clear()
            self.recorder.replay(clear=True)
        self._set_tooltip_safe("已清除本地重试录音")

    def _copy_recovered(self):
        self._before_explicit_copy()
        clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clip.set_text(self._recovered_text, -1)
        clip.store()
        self._recovered_text = ""
        self._set_tooltip_safe("已复制恢复文字 · 请核对后手动粘贴")

    def _transcribe_loop(self):
        while not self.closed:
            try:
                pcm, session = self.segments.get(timeout=0.3)
            except queue.Empty:
                continue
            if pcm is None:
                try:
                    self._finish_transcribed_session(session)
                except Exception as exc:
                    print(f"[dictation] 会话终止异常：{type(exc).__name__}", flush=True)
                finally:
                    self.segments.task_done()
                continue
            stage = "asr"
            ownership_transferred = False
            with session.training_lock:
                train_trim = session.training_trim.pop(id(pcm), None)
                ordinal = session.training_order.pop(id(pcm), None)
                span = session.audio_spans.pop(id(pcm), None)
                queued_at = session.queued_at.pop(id(pcm), time.monotonic())
            queue_wait_ms = int((time.monotonic() - queued_at) * 1000)
            try:
                if session.cancelled.is_set():
                    self._log_asr_event("cancelled", pcm_stats(pcm), attempts=0)
                    continue
                prefs = self.prefs.get()
                win = self.x11.window_class(session.target)
                prior = session.asr_prior()
                terms = select_terms(prefs, win, prior, session.title)
                # Short hints for recognition. The full dictionary is only used by the text polisher.
                hints = self._local_asr_hints(terms, session)
                ctx = build_asr_context(hints, prior[-120:])
                lock_started = time.monotonic()
                with self.asr_lock:
                    if session.cancelled.is_set() or self.closed:
                        continue
                    start = time.monotonic()
                    asr_lock_wait_ms = int((start - lock_started) * 1000)
                    rescued = bool(span and span.rescued)
                    recognized = recognize_final(self.asr, boosted(pcm) if rescued else pcm,
                                                 "" if rescued else ctx, hints, prior,
                                                 lambda: self.closed or session.cancelled.is_set(),
                                                 repair=True)
                    raw = recognized.text
                    if raw:
                        self.asr_ready = True
                    if recognized.attempts:
                        self.last_asr_activity = time.monotonic()
                    asr_ms = int((time.monotonic() - start) * 1000)
                self._log_asr_event(recognized.outcome, recognized.stats, attempts=recognized.attempts,
                                    segment=ordinal, rescued=rescued,
                                    start_ms=span.start*FRAME_MS if span else None,
                                    end_ms=span.end*FRAME_MS if span else None,
                                    first_outcome=recognized.first_outcome, asr_ms=asr_ms,
                                    asr_lock_wait_ms=asr_lock_wait_ms)
                if recognized.outcome != "ok":
                    # An extra high-gain gap scan returning empty_text twice is
                    # background noise, not a missing spoken segment.
                    if (recognized.outcome == "digital_silence" or (rescued and recognized.outcome == "empty")) and ordinal is not None:
                        session.silent_segments.add(ordinal)
                    elif recognized.outcome not in {"cancelled", "digital_silence"}:
                        session.review.mark_incomplete()
                        self._remember_failed_audio(session, pcm, recognized.outcome, ordinal)
                    continue
                if session.cancelled.is_set() or self.closed:
                    continue
                local = normalize_dictation(
                    apply_correction_rules(raw, prefs.get("correction_rules", []))
                )
                if not local:
                    self._log_asr_event("empty_after_cleanup", recognized.stats)
                    session.review.mark_incomplete()
                    self._remember_failed_audio(session, pcm, "empty_after_cleanup", ordinal)
                    continue
                stage = "postprocess"
                GLib.idle_add(self._preview, session, local)
                work = PendingUtterance(
                    pcm, train_trim, ordinal, raw, local, local, "awaiting_pair", 0,
                    asr_ms, win, tuple(terms), bool(prefs.get("persist_text_history", False)),
                    queued_at=queued_at, raw_ready_at=time.monotonic(),
                    queue_wait_ms=queue_wait_ms, asr_lock_wait_ms=asr_lock_wait_ms,
                )
                cfg = prefs["llm_polish"]
                if session.segment_mode == "batch":
                    ownership_transferred = True
                    self._accept_batch_piece(session, work)
                elif session.segment_mode == "pair":
                    # Ownership moves to the rolling buffer before the next
                    # segment can run. Each commit consumes training_pending.
                    ownership_transferred = True
                    self._process_pair(session, work, cfg)
                else:
                    if session.wake_stop_triggered and ordinal == session.segment_counter:
                        local = strip_trailing_stop_phrase(local, session.wake_stop_phrases)
                    final, status, ms = self._polish_once(session, local, cfg, terms, win)
                    stage = "delivery"
                    ownership_transferred = True
                    self._commit_current(session, replace(work, final=final, status=status, polish_ms=ms))
            except Exception as exc:
                reason = exception_reason(exc)
                self._log_asr_event(reason, pcm_stats(pcm), stage=stage)
                if not ownership_transferred and stage in {"asr", "postprocess"}:
                    session.review.mark_incomplete()
                    self._remember_failed_audio(session, pcm, reason, ordinal)
            finally:
                if not ownership_transferred and train_trim is not None:
                    self._maybe_finish_training_session(session, consumed=True)
                work = pcm = None
                self.segments.task_done()

    def _init_batch_runtime(self):
        self._batch_queue = queue.Queue(maxsize=BATCH_MAX_QUEUED)
        self._batch_sessions = {}
        self._batch_lock = threading.RLock()
        # At most one unresolved network call, including a late timed-out call.
        self._batch_slot = threading.BoundedSemaphore(1)
        self._batch_timeouts = 0
        self._batch_retry_at = 0.0
        self._batch_cooldown_key = None

    def _batch_register(self, session):
        with self._batch_lock:
            self._batch_sessions[session.training_id] = session

    def _batch_finalizing(self, session=None):
        lock = getattr(self, "_batch_lock", None)
        if lock is None:
            return False
        with lock:
            return bool(self._batch_sessions if session is None else
                        session.training_id in self._batch_sessions)

    def _release_batch(self, session):
        lock = getattr(self, "_batch_lock", None)
        if lock is not None:
            with lock:
                self._batch_sessions.pop(session.training_id, None)

    def _cancel_batch(self, session):
        if session.batch is not None:
            session.batch.cancel()
            self._release_batch(session)

    def _accept_batch_piece(self, session, work):
        jobs = ()
        try:
            if self.closed or session.cancelled.is_set():
                return
            # Capture source audio now; no LLM output in corpus, and no
            # disk commit until the session's ordinary end/cancellation gate.
            if work.ordinal is None:
                # Actual recorder tags each PCM. Preserve unexpected sources
                # rather than silently deleting a recognized piece.
                with session.batch.lock:
                    ordinal = session.batch._last_ordinal + 1
            else:
                ordinal = work.ordinal
            jobs = session.batch.add(BatchPiece(ordinal, work.raw, work.local,
                                                work.terms, work.win, work.persist))
            if work.trim is not None and getattr(self, "corpus", None):
                try:
                    self.corpus.offer(session, work.pcm, work.trim, work.raw,
                                      delivery="saved", segment_index=work.ordinal)
                except Exception as exc:
                    self._log_asr_event("batch_corpus_stage_failed", {}, stage=type(exc).__name__)
            self._log_asr_event("batch_raw_ready", {}, segment=ordinal,
                                text_chars=len(work.raw), asr_ms=work.asr_ms,
                                queue_wait_ms=work.queue_wait_ms)
        finally:
            if work.trim is not None:
                self._maybe_finish_training_session(session, consumed=True)
        for job in jobs:
            self._enqueue_batch_job(session, job)

    def _enqueue_batch_job(self, session, job):
        if session.cancelled.is_set() or self.closed:
            return
        if not job.eligible:
            self._resolve_batch_result(session, BatchResult(job, job.local, "too_long"))
        elif not session.batch_cfg.get("enabled"):
            self._resolve_batch_result(session, BatchResult(job, job.local, "off"))
        else:
            try:
                self._batch_queue.put_nowait((session, job, session.batch_cfg))
            except queue.Full:
                self._resolve_batch_result(session, BatchResult(job, job.local, "queue_full"))
        self._maybe_complete_batch(session)

    def _resolve_batch_result(self, session, result):
        return session.batch.resolve(result)

    def _polish_character_batch(self, session, job, cfg):
        text = job.local
        if session.wake_stop_triggered and job.pieces[-1].ordinal == session.segment_counter:
            # Keep the command out of model rewrites. Delivery also checks
            # unpolished drafts and commands split between jobs.
            text = strip_trailing_stop_phrase(text, session.wake_stop_phrases)
            if not text:
                return BatchResult(job, "", "stop_phrase_only")
        def cancelled():
            return (self.closed or session.cancelled.is_set() or session.late_cancelled.is_set()
                    or session.preview_accepted or session is not self.session)
        if cancelled():
            return BatchResult(job, text, "older_or_cancelled")
        try:
            wait = min(8.0, max(0.0, float(cfg.get("wait_ms", 1600)) / 1000))
        except (ValueError, TypeError):
            wait = 1.6
        if not wait or not self._batch_slot.acquire(blocking=False):
            return BatchResult(job, text, "skipped")
        started = time.monotonic()
        deadline = started + wait
        results = queue.Queue(maxsize=1)

        def call():
            try:
                out = self.polisher.polish_batch(
                    text, cfg, job.terms, app_context=job.pieces[0].win,
                    deadline=deadline, cancelled=cancelled)
                results.put_nowait(out)
            except Exception:
                results.put_nowait((text, "failed"))
            finally:
                self._batch_slot.release()

        try:
            threading.Thread(target=call, name="dictation-character-request", daemon=True).start()
        except Exception:
            self._batch_slot.release()
            return BatchResult(job, text, "failed")
        status, final = "timeout", text
        while not cancelled() and time.monotonic() < deadline:
            try:
                value, status = results.get(timeout=min(.05, max(.001, deadline-time.monotonic())))
            except queue.Empty:
                continue
            if (not cancelled() and time.monotonic() < deadline and status == "ok"
                    and isinstance(value, str) and value.strip() and safe_polish(text, value)
                    and "\n" not in value and "\r" not in value and "\x00" not in value):
                final = value
            elif status == "ok":
                status = "guarded"
            break
        if cancelled():
            final, status = text, "older_or_cancelled"
        if time.monotonic() >= deadline:
            final, status = text, "timeout"
        return BatchResult(job, final, status, int((time.monotonic()-started)*1000))

    def _batch_polish_loop(self):
        while not self.closed:
            try:
                session, job, cfg = self._batch_queue.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                if not session.cancelled.is_set():
                    try:
                        # Multi-route jobs use per-provider health. A timeout on
                        # one service must not suppress its healthy backup.
                        routes = LLMPolisher._model_entries(cfg)
                        single = session.batch_delivery == "paste" and len(routes) == 1
                        key = LLMPolisher._entry_key(routes[0]) if single else None
                        if key != self._batch_cooldown_key:
                            self._batch_cooldown_key = key
                            self._batch_timeouts = 0
                            self._batch_retry_at = 0.0
                        if single and time.monotonic() < self._batch_retry_at:
                            result = BatchResult(job, job.local, "cooldown")
                        else:
                            result = self._polish_character_batch(session, job, cfg)
                        if single:
                            if result.status == "timeout":
                                self._batch_timeouts += 1
                                if self._batch_timeouts >= 2:
                                    self._batch_retry_at = time.monotonic() + 60
                                    self._batch_timeouts = 0
                            elif result.status in ("ok", "guarded", "failed"):
                                self._batch_timeouts = 0
                    except Exception:
                        result = BatchResult(job, job.local, "failed")
                    accepted = self._resolve_batch_result(session, result)
                    if not accepted and session.batch_delivery == "paste":
                        GLib.idle_add(self._late_batch_ready, session, result)
                    if accepted or session.batch_delivery == "paste":
                        self._log_asr_event("batch_polish_terminal", {}, ticket=job.ticket,
                                            source_segments=len(job.pieces), text_chars=len(job.local),
                                            polish_status=result.status, polish_ms=result.ms)
                    self._maybe_complete_batch(session)
            finally:
                self._batch_queue.task_done()
                session = job = cfg = result = None

    def _maybe_complete_batch(self, session):
        if self.closed or session.cancelled.is_set():
            self._release_batch(session)
            return
        # Register all outstanding tickets before a fast worker can publish a
        # late result. From this point only GTK mutates the outstanding set.
        with session.batch.lock:
            if session.batch_delivery == "preview" and session.batch.sealed:
                if not session.preview_waiting and not session.batch.claimed:
                    session.preview_waiting = True
                    GLib.idle_add(self._begin_batch_preview, session)
                return
            # A submitted draft cannot safely be undone for late polishing.
            ready = session.batch.take_ready(allow_local=session.batch_delivery == "paste"
                                             and not session.enter_requested)
            if ready is None:
                return
            if session.batch_delivery == "paste":
                session.pending_late_tickets = {r.job.ticket for r in ready if r.status == "background"}
                if session.pending_late_tickets:
                    session.delivered_batches = ready
        GLib.idle_add(self._deliver_batch_session, session, ready)

    def _begin_batch_preview(self, session):
        # Only show the sealed transcript, never a speculative partial decode.
        batch = session.batch
        with batch.lock:
            if batch.cancelled or batch.claimed or self.closed:
                return False
            waiting = len(batch.results) < len(batch.jobs)
            text = session.batch_draft(batch.local_results()) if waiting else ""
        if text and session is self.session and not self._input_block(session):
            try:
                session.preview_grab = PreviewEnter(session.focus)
            except Exception as exc:
                self._log_asr_event("preview_enter_unavailable", {}, reason=type(exc).__name__)
            hint = ("润色中 · 回车仅填入原稿 · Esc 取消" if session.preview_grab
                    else "润色中 · 完成后一次粘贴 · Esc 取消")
            self.banner.preview = hint + "\n" + text
            self.banner.show_status("preview")
            self.bubble.set_state("polishing", hint)
        if self._poll_batch_preview(session):
            GLib.timeout_add(15, self._poll_batch_preview, session)
        return False

    def _poll_batch_preview(self, session):
        batch = session.batch
        if self.closed or session.cancelled.is_set() or batch.cancelled or batch.claimed:
            session.close_preview()
            return False
        with batch.lock:
            complete = len(batch.results) == len(batch.jobs)
        grab = session.preview_grab
        if grab is not None:
            if session is not self.session or self._input_block(session):
                session.edited.set()
                session.close_preview()
                if session is self.session:
                    self.banner.preview = "输入位置已变化 · 润色后复制"
                    self.banner.show_status("notice")
            else:
                try:
                    if grab.poll(complete):
                        session.preview_accepted = True
                        # A pressed key temporarily owns the X keyboard.
                        # Wait for release so the target receives Shift+Insert.
                        if grab.down():
                            return True
                except Exception:
                    session.edited.set()
                    session.close_preview()
        if not (complete or session.preview_accepted):
            return True
        session.close_preview()
        if session is self.session and session.preview_waiting:
            # The Return hint must disappear before the clipboard transaction
            # can spin a nested GTK loop (including automatic Enter).
            self.banner.preview = "正在填入原稿…" if session.preview_accepted else "正在投递…"
            self.banner.show_status("processing")
        ready = batch.take_ready(use_preview=session.preview_accepted)
        if ready is not None:
            self._log_asr_event("preview_commit", {}, local=session.preview_accepted)
            self._deliver_batch_session(session, ready)
        return False

    def _late_batch_ready(self, session, result):
        ticket = result.job.ticket
        if self.closed or session.cancelled.is_set() or ticket not in session.pending_late_tickets:
            return False
        session.pending_late_tickets.remove(ticket)
        if result.status == "ok" and result.text != result.job.local:
            session.late_edits[ticket] = result.text
        # A GTK callback can run before or inside the initial clipboard transaction.
        # In that case the initial dispatch will finish the handoff itself.
        if ((session.batch_delivery_state == "attempted" or session.copy_on_block)
                and not session.pending_late_tickets):
            self._schedule_late_replace(session)
        return False

    def _schedule_late_replace(self, session):
        # Wait for the original field to report the initial insertion.
        if (self.closed or session is not self.session or session.cancelled.is_set()
                or session.late_cancelled.is_set() or not session.late_edits):
            session.close_draft_range()
            session.watch_stop.set()
            if not self.closed and session is self.session:
                self._finish_banner_and_idle(session)
            return
        session.late_replace_pending = True
        delay_ms = max(0, math.ceil(1000 * (session.dispatched_at + 0.15 - time.monotonic())))
        GLib.timeout_add(delay_ms, self._apply_late_batch_edit, session, True)

    def _remember_recognized_session(self, session):
        sessions = [record for record in self._recent_sessions if record is not session]
        sessions.append(session)
        sessions.sort(key=lambda record: record.training_started_at)
        maximum = self._recent_sessions.maxlen or 4
        self._recent_sessions.clear()
        self._recent_sessions.extend(sessions[-maximum:])

    def _deliver_batch_session(self, session, results):
        """One completed session manuscript; never dispatch an earlier batch."""
        if self.closed or session.cancelled.is_set():
            self._release_batch(session)
            return False
        covered = {p.ordinal for r in results for p in r.job.pieces}
        gaps = set(range(1, session.segment_counter+1)) - covered - session.silent_segments
        if session is self.session:
            self.error_count += len(gaps - session.missing_segments)
        session.missing_segments.update(gaps)
        text = session.batch_draft(results)
        if session.enter_requested:
            session.enter_blocked = not all(
                (r.status == "ok" and r.text.strip()) or
                (r is results[-1] and r.status == "stop_phrase_only" and not r.text)
                for r in results)
        if session.missing_segments:
            session.repair_results = tuple(results)
        if text and session is self.session:
            self.last_text = text
            self._last_text_batch = True
        delivery = {}
        dispatch_started = time.monotonic()
        if text:
            try:
                if session.batch_delivery == "copy":
                    if not session.recognized:
                        self._remember_recognized_session(session)
                    session.recognized.append(text)
                    session.draft += text
                    delivery.update(state="saved", reason="batch_copy_only")
                else:
                    self._deliver_segment(session, text, delivery, threading.Event())
            except Exception as exc:
                # An exception can happen after the key attempt. Keep an
                # explicit copyable manuscript, but never retry automatically.
                if not session.recognized:
                    self._remember_recognized_session(session)
                    session.recognized.append(text)
                delivery.update(state="uncertain", reason="delivery_exception_"+type(exc).__name__)
            state = delivery.get("state", "uncertain")
            if state == "saved":
                session.unsent_parts.append(text)
        else:
            state = "empty"
        dispatched_at = time.monotonic()
        if state != "attempted":
            session.close_draft_range()
        session.batch_delivery_state = state
        session.batch_delivery_reason = delivery.get("reason", "no_text")
        if state == "attempted":
            session.delivered_text = text
            session.dispatched_at = dispatched_at
        if ((state == "attempted" or session.copy_on_block)
                and session.delivered_batches and not session.pending_late_tickets):
            self._schedule_late_replace(session)
        keep_watch_for_late = (
            session.batch_delivery == "paste"
            and state == "attempted"
            and (session.pending_late_tickets or session.late_replace_pending)
            and not session.late_cancelled.is_set()
            and not session.edited.is_set()
        )
        self._log_asr_event("batch_session_" + state, {}, batches=len(results),
                            source_segments=sum(len(r.job.pieces) for r in results),
                            reason=delivery.get("reason", "no_text"), text_chars=len(text),
                            stop_to_dispatch_ms=int((dispatched_at-session.batch_stop_at)*1000) if session.batch_stop_at else 0,
                            dispatch_ms=int((dispatched_at-dispatch_started)*1000))
        def settle():
            try:
                if self.closed or session.cancelled.is_set():
                    return
                for r in results:
                    if self.closed or session.cancelled.is_set():
                        return
                    if (r.job.pieces and all(piece.persist for piece in r.job.pieces)
                            and self.prefs.get().get("persist_text_history", False)
                            and state in ("sent", "saved", "attempted", "uncertain")):
                        append_history(
                            r.job.raw, r.job.local, r.text if state == "sent" else "",
                            r.status, r.ms, r.job.pieces[0].win,
                            delivery=state, candidate=r.text, persist_enabled=True,
                            source_parts=[{"ordinal": piece.ordinal, "raw_offset": piece.source_offset,
                                           "raw_chars": len(piece.raw), "local_chars": len(piece.local)}
                                          for piece in r.job.pieces],
                        )
                if getattr(self, "corpus", None):
                    self.corpus.finalize_delivery(session, state)
                self._end_training_session(session)
            finally:
                if not keep_watch_for_late:
                    session.watch_stop.set()
                session.batch.release_payload()
                session.batch_cfg = {}
                self._release_batch(session)
                GLib.idle_add(self._on_session_finished, session)
        threading.Thread(target=settle, name="dictation-batch-finalize", daemon=True).start()
        return False

    def _apply_late_batch_edit(self, session, stop_watch=False):
        """Replace an already-pasted local batch draft with a late LLM polish.

        Mouse movement/clicks that keep focus are allowed; abort immediately on
        keyboard input, active window change, or focus change.
        """
        reason = "skipped"
        replaced = copied = False
        draft = session.draft_range
        revised = ""
        try:
            if (self.closed or session is not self.session or session.cancelled.is_set()
                    or session.late_cancelled.is_set()):
                reason = "older_or_cancelled"
                return False
            if ((session.batch_delivery_state != "attempted" and not session.copy_on_block)
                    or not session.delivered_batches):
                reason = "not_attempted"
                return False
            with session.batch.lock:
                edits = session.late_edits.copy()
            if not edits:
                reason = "no_edits"
                return False
            revised_batches = tuple(
                replace(r, text=edits.get(r.job.ticket, r.text))
                for r in session.delivered_batches
            )
            revised = session.batch_draft(revised_batches)
            if not revised or revised == session.delivered_text:
                reason = "unchanged"
                return False
            if "\n" in revised or "\r" in revised or "\x00" in revised:
                reason = "unsafe_chars"
                return False
            target = session.target
            def valid():
                return (not self.closed and session is self.session
                        and not session.cancelled.is_set()
                        and not session.late_cancelled.is_set()
                        and not session.copy_on_block and not self._input_block(session))

            if not valid():
                reason = "copy_only"
                copied = self._copy_blocked(session, revised)
                return False
            guard = getattr(self, "_clipboard_guard", None)
            # An XTest dispatch or clipboard read does not prove insertion.
            # Never undo: replace only a positively identified selection.
            if draft is None:
                reason = "field_unavailable" if session.field_id is None else "field_listener_unavailable"
            elif guard is None or guard.generation != draft.generation:
                reason = "clipboard_generation_changed"
            elif not guard.owns_pending():
                reason = "clipboard_ownership_changed"
            elif draft.expected != session.delivered_text:
                reason = "draft_mismatch"
            if reason != "skipped":
                copied = self._copy_blocked(session, revised)
                return False

            def selectable():
                return valid() and not draft.invalid and guard.generation == draft.generation

            if not draft.select(selectable, guard.backend.wait_delivery) or not selectable():
                reason = "range_unavailable"
                copied = self._copy_blocked(session, revised)
                return False
            # Selecting text can change PRIMARY. Claim both selections only
            # afterwards, then check the exact bounds again before dispatch.
            def selected():
                return valid() and draft.selected()

            if (not selected() or not guard.prepare(revised, selected, persistent=True, replace=True)
                    or not guard.verify_persistent(revised, selected)
                    or not guard.owns_pending() or not selected()):
                reason = "selection_changed"
                copied = self._copy_blocked(session, revised)
                return False
            draft.observed = draft.expected
            guard.mark_dispatched()
            if not self.x11.paste(target):
                reason = "paste_failed"
                copied = guard.owns_pending()
                return False

            def confirmed():
                return not draft.invalid and draft.observed == revised

            if (not guard.backend.wait_delivery(confirmed, lambda: valid() and not draft.invalid,
                                                DELIVERY_TIMEOUT) or not confirmed() or not valid()):
                reason = "replacement_unconfirmed"
                copied = guard.owns_pending()
                return False
            session.delivered_text = revised
            session.recognized[:] = [revised]
            self.last_text = revised
            self._last_text_batch = True
            replaced = True
            reason = "replaced"
            self.banner.preview = "已用润色稿替换"
            self.bubble.set_state("success", "已用润色稿替换")
            GLib.timeout_add(1600, self._finish_banner_and_idle, session)
            return False
        except Exception as exc:
            reason = "replace_exception_" + type(exc).__name__
            if revised and not replaced:
                copied = self._copy_blocked(session, revised)
            return False
        finally:
            if draft is not None:
                try:
                    if not replaced and session is self.session and draft.selected():
                        from gi.repository import Atspi
                        Atspi.Text.set_caret_offset(draft.source, draft.caret)
                except Exception:
                    pass
                if session.draft_range is draft:
                    session.close_draft_range()
            session.late_replace_pending = False
            self._log_asr_event("batch_late_replace", {}, replaced=replaced, reason=reason)
            if stop_watch:
                session.watch_stop.set()
            if stop_watch and session is self.session and not self.closed:
                if copied:
                    self.banner.preview = ("替换未确认，请核对正文 · 润色稿已复制"
                                           if reason in ("replacement_unconfirmed", "paste_failed")
                                           else "润色稿已复制到剪贴板，可直接粘贴")
                    self.bubble.set_state("saved", self.banner.preview)
                    GLib.timeout_add(3000, self._finish_banner_and_idle, session)
                elif not replaced:
                    self._finish_banner_and_idle(session)

    def _process_pair(self, session, work, cfg):
        if session.cancelled.is_set():
            if work.trim is not None:
                self._maybe_finish_training_session(session, consumed=True)
            return
        previous = session.pair.push(work)
        if session.cancelled.is_set():
            # Cancellation may race the push. Only the owner that takes an
            # item accounts for its pending training work.
            dropped = session.pair.discard()
            if dropped is not None and dropped.trim is not None:
                self._maybe_finish_training_session(session, consumed=True)
            if previous is not None and previous.trim is not None:
                self._maybe_finish_training_session(session, consumed=True)
            return
        if previous is None:
            GLib.idle_add(self._preview_pair, session, work.final)
            return
        prev, cur, status, ms = previous.final, work.final, "failed", 0
        earlier = session.review.recent(review_settings(cfg).context_chars)
        try:
            prev, cur, status, ms = run_pair_review(
                self.polisher, previous.final, work.final, cfg,
                tuple(dict.fromkeys((*previous.terms, *work.terms))),
                previous_context=earlier, slots=self._polish_slots,
                cancelled=lambda: self.closed or session.cancelled.is_set() or session is not self.session,
            )
            if status == "ok" and not pair_safe(previous.local, work.local, prev, cur, earlier):
                prev, cur, status = previous.final, work.final, "guarded"
        except Exception:
            prev, cur, status = previous.final, work.final, "failed"
        # Failure cannot destroy a candidate from the preceding successful pair.
        old = replace(previous, final=prev, status="ok" if status == "ok" else
                      previous.status if previous.status == "ok" else status,
                      polish_ms=ms)
        next_work = replace(work, final=cur, status=status, polish_ms=ms)
        replaced = session.pair.replace(work, next_work)
        print(f"[dictation] 双段复核 status={status} {ms}ms", flush=True)
        # finish_enqueued is set only after the recorder has emitted its final
        # PCM. Matching the last emitted ordinal proves there is no future
        # audio for this session. Both drafts are ready and unattempted: a
        # single X11 transaction prevents its first receipt blocking its tail.
        with session.training_lock:
            final_pair = (session.finish_enqueued and work.ordinal is not None
                          and work.ordinal == session.segment_counter)
        if replaced and final_pair:
            tail = session.pair.flush()
            if tail is not None:
                self._commit_utterances(session, (old, tail))
                return
        self._commit_utterance(session, old)
        GLib.idle_add(self._preview_pair, session, cur)

    def _preview_pair(self, session, text):
        if session is self.session and not session.cancelled.is_set() and not self.closed:
            self.banner.preview = "双段整理 · 待下一句／结束录音后输入：" + text.replace("\n", " ")[-36:]
            self.banner.area.queue_draw()
        return False

    def _commit_current(self, session, work):
        # Defer only a possible command at a cut in voice-started recording.
        # The existing session end marker flushes any unconfirmed remainder.
        previous = session.pair.flush()
        if previous is not None:
            if (session.wake_stop_triggered and work.ordinal == session.segment_counter
                    and previous.ordinal + 1 == work.ordinal):
                self._commit_utterances(session, (previous, work))
                return
            self._commit_utterance(session, previous)
        if (session.wake_stop_phrases and work.ordinal is not None
                and not (session.finish_enqueued and work.ordinal == session.segment_counter)
                and possible_stop_prefix(work.final, session.wake_stop_phrases)):
            session.pair.push(work)
            if session.cancelled.is_set() and session.pair.discard() is not None and work.trim is not None:
                self._maybe_finish_training_session(session, consumed=True)
        else:
            self._commit_utterance(session, work)

    def _commit_utterance(self, session, work):
        self._commit_utterances(session, (work,))

    def _deliver_utterance_batch(self, session, parts, delivery, done, final_stop=False):
        """One GUI delivery transaction; original recognition span boundaries
        still exist in copy history, corpus metadata and review."""
        try:
            start = len(session.recognized)
            joined = join_batch_text(parts)
            if final_stop:
                cleaned = strip_trailing_stop_phrase(joined, session.wake_stop_phrases)
                if cleaned != joined:
                    # A command may span both parts of a final pair. Preserve
                    # only the surviving prefix in history, review and context.
                    parts = list(parts)
                    remaining = len(cleaned)
                    for i, part in enumerate(parts):
                        parts[i] = part[:remaining]
                        remaining -= len(parts[i])
                    delivery["cleaned_parts"] = parts
                    joined = cleaned
            if not joined:
                delivery.update(state="empty", reason="stop_phrase_only")
                return False
            self._deliver_segment(session, joined, delivery, threading.Event())
            if (len(parts) > 1 and len(session.recognized) == start + 1
                    and session.recognized[start] == joined):
                session.recognized[start:] = [part for part in parts if part]
        finally:
            done.set()
        return False

    def _commit_utterances(self, session, works):
        """Claim each work exactly once, optionally submit the final pair as
        one paste; preserve independent source PCM, raw and decision records."""
        with session.training_lock:
            selected = []
            for work in works:
                if work.work_id not in session.commit_claims:
                    session.commit_claims.add(work.work_id)
                    selected.append(work)
        if not selected:
            return
        try:
            if self.closed or session.cancelled.is_set():
                return
            parts = [work.final for work in selected]
            dispatch_started = time.monotonic()
            done = threading.Event()
            delivery = {}
            final_stop = session.wake_stop_triggered and selected[-1].ordinal == session.segment_counter
            if len(selected) == 1 and not final_stop:
                GLib.idle_add(self._deliver_segment, session, parts[0], delivery, done)
            else:
                GLib.idle_add(self._deliver_utterance_batch, session, parts, delivery, done, final_stop)
            while not self.closed and not done.wait(.2):
                pass
            state = delivery.get("state", "cancelled")
            dispatch_finished = time.monotonic()
            parts = delivery.get("cleaned_parts", parts)
            if session.auto_enter and any(parts) and (
                    state != "sent" or any(part and work.status != "ok"
                                           for work, part in zip(selected, parts))):
                session.enter_blocked = True
            for work, final in zip(selected, parts):
                if not final:
                    continue
                session.context = (session.context + "\n" + final)[-600:]
                try:
                    if state in ("sent", "saved", "uncertain") and not session.cancelled.is_set():
                        if state == "saved":
                            session.unsent_parts.append(final)
                        if state == "uncertain":
                            # It may already be in the destination. No replay,
                            # and no positive delivery inference for full review.
                            session.review.mark_incomplete()
                        else:
                            session.review.record(work.raw, work.local, final, work.status, state, terms=work.terms)
                        if work.persist and self.prefs.get().get("persist_text_history", False):
                            append_history(
                                work.raw, work.local, final if state == "sent" else "",
                                work.status, work.polish_ms, work.win, delivery=state, candidate=final,
                                persist_enabled=True,
                            )
                        if work.trim is not None and getattr(self, "corpus", None):
                            # Each clip retains its source raw and PCM only.
                            # A delivery uncertainty is not an ASR failure.
                            self.corpus.offer(session, work.pcm, work.trim, work.raw,
                                              delivery=state, segment_index=work.ordinal)
                    elif not session.cancelled.is_set():
                        session.review.mark_incomplete()
                    self._log_asr_event("delivery_" + state, {}, reason=delivery.get("reason", "cancelled"),
                                        text_chars=len(final), polish_status=work.status,
                                        delivery_batch_size=len(selected))
                    post_asr_ms = int((dispatch_started - work.raw_ready_at) * 1000) if work.raw_ready_at else 0
                    end_to_end_ms = int((dispatch_finished - work.queued_at) * 1000) if work.queued_at else 0
                    print(f"[dictation] ASR {work.asr_ms}ms audio={len(work.pcm)*1000//(SAMPLE_RATE*2)}ms "
                          f"polish={work.status} {work.polish_ms}ms delivery={state} "
                          f"segment={work.ordinal or 0} mode={session.segment_mode} queue_wait={work.queue_wait_ms}ms "
                          f"asr_lock_wait={work.asr_lock_wait_ms}ms post_asr={post_asr_ms}ms "
                          f"dispatch={int((dispatch_finished-dispatch_started)*1000)}ms queued_to_dispatch={end_to_end_ms}ms "
                          f"delivery_batch={len(selected)}",
                          flush=True)
                except Exception as exc:
                    # Keep settling the other source clips independently.
                    session.review.mark_incomplete()
                    self._log_asr_event(exception_reason(exc), pcm_stats(work.pcm), stage="delivery")
        except Exception as exc:
            # Dispatch may already have happened; never retry an ambiguous paste.
            session.enter_blocked = True
            session.review.mark_incomplete()
            self._log_asr_event(exception_reason(exc), pcm_stats(selected[0].pcm), stage="delivery")
        finally:
            for work in selected:
                if work.trim is not None:
                    self._maybe_finish_training_session(session, consumed=True)

    def _try_auto_enter(self, session, confirmed):
        # GTK only. Claim even a skipped attempt, including across nested
        # clipboard event loops. Never retry an ambiguous key dispatch.
        if not session.enter_requested or session.enter_status:
            return
        session.enter_status = "skipped"
        reason = ""
        try:
            if not confirmed:
                reason = "not_confirmed"
            elif session.enter_blocked:
                reason = "blocked"
            elif self.closed:
                reason = "closed"
            elif self.session_active:
                reason = "session_active"
            elif session is not self.session:
                reason = "new_session"
            elif session.cancelled.is_set():
                reason = "cancelled"
            elif session.late_cancelled.is_set():
                reason = "late_cancelled"
            elif session.mic_interrupted:
                reason = "mic_interrupted"
            elif session.capture_outcome:
                reason = "capture_" + str(session.capture_outcome)
            elif session.missing_segments:
                reason = "missing_segments"
            elif self.error_count:
                reason = "errors"
            elif session.draft:
                reason = "draft"
            elif session.unsent_parts:
                reason = "unsent_parts"
            elif session.uncertain_delivery:
                reason = "uncertain_delivery"
            elif self._settings_open:
                reason = "settings_open"
            elif block := self._input_block(session):
                reason = block
            else:
                prefs = self.prefs.get()
                if prefs.get("wake_word", {}).get("auto_enter") is not True:
                    reason = "pref_off"
                elif prefs.get("llm_polish", {}).get("enabled") is not True:
                    reason = "polish_off"
                elif not self.x11.press_enter(session.target, session.focus):
                    reason = "press_enter_failed"
                else:
                    session.enter_status = "sent"
        except Exception:
            session.enter_status = "error"
            reason = "exception"
        finally:
            print(f"[dictation] wake_auto_enter={session.enter_status}"
                  + (f" reason={reason}" if reason else ""), flush=True)

    def _input_block(self, session):
        if not session.target or self.x11.active_window() != session.target:
            return "active_window_changed"
        if session.focus and session.focus != self.x11.focus():
            return "focus_changed"
        if session.field_id is not None and self.field_focus.current != session.field_id:
            return "focus_changed"
        if session.edited.is_set():
            return "intervening_input"
        return ""

    def _copy_blocked(self, session, text):
        # Never inject a key or replace PRIMARY on this path. Keep the menu
        # candidate available even if the desktop clipboard is unavailable.
        if (self.closed or session is not self.session or session.cancelled.is_set()
                or session.late_cancelled.is_set() or not text):
            return False
        try:
            self._write_clipboard(text)
        except Exception as exc:
            print(f"[dictation] clipboard copy failed: {type(exc).__name__}", file=sys.stderr)
            return False
        self._set_tooltip_safe("已复制到剪贴板，可直接粘贴")
        return True

    def _deliver_segment(self, session, text, delivery, done):
        try:
            if session.cancelled.is_set() or self.closed:
                delivery.update(state="cancelled", reason="cancelled")
                return False
            # X11 only acknowledges injected key events, not text acceptance by
            # the target app. Save the recognized text for an explicit copy.
            if not session.recognized:
                self._remember_recognized_session(session)
            session.recognized.append(text)
            batch = session.segment_mode == "batch"
            sent = False
            reason = "paste_dispatch_failed"
            try:
                if session is not self.session:
                    reason = "older_session"
                elif session.draft:
                    reason = self._input_block(session) or "earlier_unsent_text"
                elif block := self._input_block(session):
                    reason = block
                else:
                    paste = self._paste_session_text if batch else self._paste_text
                    sent = paste(
                        text, session.target,
                        lambda: (session is self.session and not session.cancelled.is_set()
                                 and not session.draft and not self._input_block(session)),
                    )
                    if sent:
                        last_reason = getattr(self, "_last_paste_reason", "")
                        reason = (last_reason if last_reason in
                                  ("selection_payload_served_unverified", "selection_payload_served_restore_pending",
                                   "clipboard_paste_attempted_unverified")
                                  else "key_events_dispatched_unverified")
                    else:
                        reason = getattr(self, "_last_paste_reason", reason)
                        if reason != "clipboard_delivery_unconfirmed":
                            reason = self._input_block(session) or reason
            except Exception as exc:
                reason = exception_reason(exc)
                print(f"[dictation] 粘贴失败：{reason}", file=sys.stderr, flush=True)
            delivery["reason"] = reason
            if session is self.session:
                self.last_text = text
                self._last_text_batch = batch
            if sent and batch:
                # One STOP transaction; XTest only accepted the keys, not the
                # target application's text. No receipt-based blocking/replay.
                delivery["state"] = "attempted"
                self._set_tooltip_safe("已尝试输入，请核对 · 本次文字留在剪贴板")
            elif sent:
                self.delivered_count += 1
                delivery["state"] = "sent"
                if reason == "selection_payload_served_restore_pending":
                    self._set_tooltip_safe("目标已读取本次文字 · 原剪贴板待手动恢复")
            else:
                session.draft = join_batch_text((session.draft, text))
                if reason == "clipboard_delivery_unconfirmed":
                    # A key request may already have pasted this text. Keep it
                    # in session.recognized, but not the definitely-unsent
                    # pending buffer, and block further automatic delivery.
                    session.uncertain_delivery = True
                    delivery["state"] = "uncertain"
                    self._set_tooltip_safe("粘贴请求未获确认 · 请核对窗口和本次历史全文；勿重复输入")
                else:
                    if not batch:
                        self.pending_text = join_batch_text((self.pending_text, text))
                    delivery["state"] = "saved"
                    print(f"[dictation] 未自动输入({reason})，文字已暂存（{len(text)}字）", flush=True)
                    if reason in ("active_window_changed", "focus_changed", "intervening_input"):
                        session.copy_on_block = True
                    protected = reason.startswith("clipboard_")
                    self._set_tooltip_safe(("文字未自动输入 · 右键复制本次待送达部分" if batch else
                                            "为避免误贴，文字已暂存 · 右键复制待取回文字")
                                           if protected else "文字已暂存 · 右键复制待取回文字")
                    if session.copy_on_block:
                        suffix = join_batch_text((*session.unsent_parts, text))
                        session.clipboard_saved = self._copy_blocked(session, suffix)
                        session.copied_draft = session.clipboard_saved
            if session is self.session:
                self.banner.preview = ("" if sent else
                                       "已复制到剪贴板，可直接粘贴" if session.clipboard_saved else
                                       "粘贴未确认 · 请核对本次识别全文" if session.uncertain_delivery
                                       else "剪贴板保护 · 文字已暂存" if reason.startswith("clipboard_")
                                       else "未自动输入 · 右键复制待取回文字")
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
        if (getattr(self, "_last_text_batch", False)
                or getattr(self.session, "batch", None) is not None
                or self._batch_finalizing()):
            self._set_tooltip_safe("批次文稿不自动重复输入 · 可从该次历史复制，核对后粘贴")
            return
        if getattr(self.session, "uncertain_delivery", False) or getattr(
                getattr(self, "_clipboard_guard", None), "dispatched", False):
            self._set_tooltip_safe("上次粘贴未确认 · 请从历史复制并核对，不重复自动输入")
            return
        target = self.x11.active_window()
        if self._paste_text(self.last_text, target):
            self.bubble.set_state("success", "已重新输入上次文字")
            GLib.timeout_add(1500, self._return_to_ready)
        elif getattr(self, "_last_paste_reason", "").startswith("clipboard_"):
            self._set_tooltip_safe("剪贴板已保留 · 请从右键菜单复制历史文字后手动粘贴")

    def _set_tooltip_safe(self, text: str) -> bool:
        if not self.closed:
            self.bubble.set_tooltip_text(text)
        return False

    def _paste_text(self, text, target_window, still_valid=lambda: True):
        session = self.session
        self._last_paste_reason = "paste_dispatch_failed"
        if not text or not target_window or self.x11.active_window() != target_window:
            return False
        if "\n" in text or "\r" in text or "\x00" in text:
            return False
        try:
            if getattr(self, "_clipboard_guard", None) is None:
                self._clipboard_guard = ClipboardGuard(GtkX11Clipboard(Gtk, Gdk, GLib))
        except Exception:
            self._last_paste_reason = "clipboard_unavailable"
            return False
        guard = self._clipboard_guard
        focus = self.x11.focus()

        def valid():
            return (not self.closed and self.x11.active_window() == target_window
                    and self.x11.focus() == focus and still_valid())

        try:
            clients = guard.target_clients(target_window, focus)
        except Exception:
            clients = ()
        if not clients:
            self._last_paste_reason = "clipboard_target_unverifiable"
            return False
        if not guard.prepare(text, valid, clients=clients):
            self._last_paste_reason = guard.reason
            return False
        if not guard.verify_and_arm(text, clients, valid):
            self._last_paste_reason = guard.reason
            self._restore_clipboards()
            return False
        target_valid = valid()
        if not target_valid or not guard.owns_pending():
            self._last_paste_reason = ("intervening_input" if not target_valid
                                       else "clipboard_changed")
            self._restore_clipboards()
            return False
        # XTest only schedules keys. The target can request clipboard data
        # asynchronously, possibly after our UI callback has returned.
        generation = guard.generation
        guard.mark_dispatched()
        try:
            key_dispatched = self.x11.paste(target_window)
        except Exception:
            key_dispatched = False
        confirmed = guard.wait_consumed()
        counts = guard.receipt_counts()
        if session.auto_enter:
            if confirmed and key_dispatched and counts["post_reads"] and generation == guard.generation:
                session.segment_paste_confirmed = True
            else:
                session.enter_blocked = True
        print("[dictation] clipboard_receipt confirmed=" + str(int(confirmed)) + " "
              + " ".join(f"{key}={value}" for key, value in counts.items()), flush=True)
        if confirmed:
            self._restore_clipboards(generation)
            if key_dispatched:
                self._last_paste_reason = ("selection_payload_served_restore_pending"
                                           if guard.restore_failed else "selection_payload_served_unverified")
                return True
        else:
            # Do not restore the old text based on elapsed time. If the target
            # eventually retrieves the lease, settle after its quiet period;
            # otherwise leave the lease and its original snapshot intact.
            expires = time.monotonic() + 15

            def settle():
                if not guard.settle_late(generation):
                    return False
                return time.monotonic() < expires

            GLib.timeout_add(100, settle)
        self._last_paste_reason = "clipboard_delivery_unconfirmed"
        return False

    def _paste_session_text(self, text, target_window, still_valid=lambda: True):
        """One-shot STOP delivery. Keep the validated new clipboard contents.

        Many apps, notably real Chromium contenteditables, consume a correct
        X11 selection without GTK/XRes giving a trustworthy target receipt.
        Never restore an old URL on a receipt/timer, and never replay a key.
        """
        self._last_paste_reason = "paste_dispatch_failed"
        if (not text or not target_window or self.x11.active_window() != target_window
                or "\n" in text or "\r" in text or "\x00" in text):
            return False
        try:
            if getattr(self, "_clipboard_guard", None) is None:
                self._clipboard_guard = ClipboardGuard(GtkX11Clipboard(Gtk, Gdk, GLib))
        except Exception:
            self._last_paste_reason = "clipboard_unavailable"
            return False
        guard = self._clipboard_guard
        focus = self.x11.focus()

        def valid():
            return (not self.closed and self.x11.active_window() == target_window
                    and self.x11.focus() == focus and still_valid())

        session = self.session
        replace = session.batch_delivery in ("paste", "preview")
        clients = ()
        if session.enter_requested and not session.enter_blocked:
            try:
                clients = guard.target_clients(target_window, focus)
            except Exception:
                pass  # Retain ordinary paste even if XRes is unavailable.
        if not valid() or not guard.prepare(text, valid, clients=clients, persistent=True, replace=replace):
            self._last_paste_reason = guard.reason or "intervening_input"
            return False
        verified = (guard.verify_and_arm(text, clients, valid) if clients
                    else guard.verify_persistent(text, valid))
        if not verified or not valid() or not guard.owns_pending():
            self._last_paste_reason = guard.reason or "clipboard_changed"
            return False
        # New lease remains current; user may copy another value at any time,
        # explicitly restore its saved predecessor, or record a new session.
        generation = guard.generation

        def current():
            return generation == guard.generation and guard.owns_pending() and valid()

        with _watch_paste_insertion(session.field_id if clients else None, len(text)) as inserted:
            if not current():
                self._last_paste_reason = "clipboard_changed"
                return False
            if session.batch_delivery == "paste" and session.delivered_batches and not session.enter_requested:
                session.draft_range = DraftRange.watch(session.field_id, text, generation)
            guard.mark_dispatched()
            try:
                attempted = self.x11.paste(target_window)
            except Exception:
                attempted = False
            if attempted and session.enter_requested:
                try:
                    budget = float(self.prefs.get().get("llm_polish", {}).get("wait_ms", 1600)) / 1000
                except (TypeError, ValueError, OverflowError):
                    budget = 1.6
                timeout = max(DELIVERY_TIMEOUT, min(8.0, budget))
                confirmed = clients and guard.wait_for_enter(current, inserted, timeout=timeout) and current()
                if not confirmed:
                    leases = []
                    pending = getattr(guard, "pending", None)
                    if isinstance(pending, dict):
                        for item in pending.values():
                            lease = item.lease
                            leases.append({
                                "direct": bool(getattr(lease, "direct_read_at", 0)),
                                "probe": getattr(lease, "enter_probe", None),
                                "client": getattr(lease, "client_reads", 0),
                                "process": getattr(lease, "process_reads", 0),
                                "post": getattr(lease, "post_reads", 0),
                                "unclassified": getattr(lease, "unclassified_reads", 0),
                            })
                    print("[dictation] enter_confirm_failed"
                          f" field={session.field_id is not None}"
                          f" clients={bool(clients)}"
                          f" budget_ms={int(timeout * 1000)}"
                          f" insert={getattr(inserted, 'stats', None)}"
                          f" leases={leases}", flush=True)
                self._try_auto_enter(session, confirmed)
        self._last_paste_reason = ("clipboard_paste_attempted_unverified" if attempted
                                   else "clipboard_delivery_unconfirmed")
        print("[dictation] clipboard_session_attempt key_dispatch=" + str(int(bool(attempted)))
              + " replace=" + str(int(replace)),
              flush=True)
        return bool(attempted)

    def _restore_clipboards(self, gen=None):
        guard = getattr(self, "_clipboard_guard", None)
        if guard is not None:
            guard.restore(gen)
        return False

    def _before_explicit_copy(self):
        # In persistent batch mode the new clipboard is intentionally retained.
        # An explicit new copy replaces only what the user asked to copy; never
        # briefly reinstate an older clipboard value before that action.
        if not getattr(getattr(self, "_clipboard_guard", None), "persistent", False):
            self._restore_clipboards()

    def _history_texts(self):
        return tuple(text for rec in reversed(tuple(self._recent_sessions))
                     if (text := join_batch_text(rec.recognized)))

    def _copy_history_shortcut(self, index):
        if self.closed or self._settings_open:
            return
        # Clipboard ownership is also used by ASR delivery. Never race a paste,
        # a recording, or a pending-media recovery with a global copy action.
        if self._asr_busy() or self._batch_finalizing() or self._asr_unloading:
            self._set_tooltip_safe("听写收尾后再使用历史复制快捷键")
            return
        histories = self._history_texts()
        if not 0 <= index < len(histories):
            self._set_tooltip_safe("还没有对应的历史文字")
            return
        self._copy_recognized_text(histories[index])

    def _copy_session_text(self, session):
        # This is explicitly a copy, never repeat-paste. It contains recognized
        # text only, including segments whose delivery was attempted earlier.
        self._copy_recognized_text(join_batch_text(session.recognized))

    def _copy_review_candidate(self, session):
        result = session.review.copy_candidate()
        if result and not session.cancelled.is_set():
            self._copy_recognized_text(result[0])

    def _write_clipboard(self, text):
        self._before_explicit_copy()
        clip = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clip.set_text(text, -1)
        clip.store()

    def _copy_recognized_text(self, text):
        # Menu activation binds the exact full string visible at construction.
        # Neither later segment arrival nor session deque rotation changes it.
        if not text:
            return
        self._write_clipboard(text)
        if self.session.unsent_parts and text == join_batch_text(self.session.unsent_parts):
            self.session.copied_draft = True
            if self.bubble.state == "saved":
                self.bubble.set_state("idle")
        self._set_tooltip_safe("已复制该次已识别文字 · 含曾尝试发送的文字，请核对后粘贴")

    def _copy_pending(self):
        self._before_explicit_copy()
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

    def _pending_detail(self):
        count = len(self._prune_failed_audio())
        detail = []
        if count:
            detail.append(f"有 {count} 段未识别 · 右键重试（仅内存2分钟）")
        if self.session.clipboard_saved:
            detail.append("已复制到剪贴板，历史中仍可取回")
        if self.pending_text:
            detail.append("有待取回文字 · 右键复制")
        if getattr(self.session, "batch", None) is not None:
            if self.session.unsent_parts and not self.session.copied_draft:
                detail.append("本次待送达文稿 · 右键复制本次待送达部分")
            elif self.session.batch_delivery_state in ("attempted", "uncertain"):
                detail.append("本次文稿已尝试输入 · 核对后可从历史复制")
        guard = getattr(self, "_clipboard_guard", None)
        if getattr(guard, "replaced", False) and guard.pending:
            detail.append("粘贴优先 · 可从历史重新复制")
        elif getattr(guard, "persistent", False) and guard.pending:
            detail.append("可手动恢复先前剪贴板 · 不覆盖后来复制的内容")
        elif (getattr(self.session, "uncertain_delivery", False)
                or getattr(guard, "dispatched", False)):
            detail.append("原剪贴板待恢复 · 右键恢复" if getattr(guard, "restore_failed", False)
                          else "粘贴未确认 · 核对本次历史全文")
        if self._recovered_text:
            detail.append("有恢复文字 · 右键复制")
        return " · ".join(detail)

    def _return_to_ready(self) -> bool:
        if (not self.session_active and not getattr(self, "_recovery_inflight", False)
                and self.bubble.state not in {"listening", "warming"}):
            pending = self.session.unsent_parts and not self.session.copied_draft
            self.bubble.set_state("saved" if pending else "idle", self._pending_detail())
        self._sync_wake_pause()
        return False

    def show_menu(self, event) -> None:
        menu = Gtk.Menu()
        physical=getattr(self.asr,"_gpu",None)
        dev_label=physical.name if physical else {"rocm":"ROCm","cuda":"CUDA","cpu":"CPU","auto":"自动选卡"}.get(self.asr.device,self.asr.device)
        if self._asr_unloading:
            status_text = "正在卸载"
        elif self.asr_ready:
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
        if getattr(self,"_model_warning",""):
            warning=Gtk.MenuItem(label=self._model_warning)
            warning.set_sensitive(False);menu.append(warning)
        unload = Gtk.MenuItem(label="卸载听写 ASR（释放显存）")
        unload.set_sensitive(not self._asr_busy() and not self._asr_unloading
                             and bool(self.asr_ready or self.asr.process is not None))
        unload.connect("activate", lambda *_: self._request_asr_unload())
        menu.append(unload)
        menu.append(Gtk.SeparatorMenuItem())
        hint = Gtk.MenuItem(label=f"按 {self.hotkey_label} 开始/结束录音")
        hint.set_sensitive(False)
        menu.append(hint)
        if getattr(self,"_hotkey_warning",""):
            warning=Gtk.MenuItem(label=self._hotkey_warning)
            warning.set_sensitive(False)
            menu.append(warning)
        seg_hint = Gtk.MenuItem(label=f"静音 {self.silence_ms / 1000:g} 秒自动成段输入")
        seg_hint.set_sensitive(False)
        menu.append(seg_hint)
        repeat = Gtk.MenuItem(label="再次输入上次文字")
        guard = getattr(self, "_clipboard_guard", None)
        repeat.set_sensitive(bool(self.last_text) and not self.session.uncertain_delivery
                             and not getattr(self, "_last_text_batch", False)
                             and self.session.batch is None and not self._batch_finalizing()
                             and not getattr(guard, "dispatched", False))
        repeat.connect("activate", lambda *_: self._repeat_last_text())
        menu.append(repeat)
        if guard is not None and (guard.dispatched or guard.persistent) and guard.pending and not guard.replaced:
            restore = Gtk.MenuItem(label=("恢复先前剪贴板（上次恢复失败）" if guard.restore_failed
                                          else "恢复先前剪贴板（请先核对粘贴）"))
            restore.set_tooltip_text("只恢复仍由听写拥有的选区，不覆盖你后来复制的新内容。")
            restore.connect("activate", lambda *_: self._restore_clipboards())
            menu.append(restore)
        if self.pending_text:
            pending = Gtk.MenuItem(label="复制待取回文字（将替换剪贴板）")
            pending.connect("activate", lambda *_: self._copy_pending())
            menu.append(pending)
        from dictation_menu_preview import preview as menu_preview
        past = 0
        in_progress = self.session_active or self._pending_stop_active or self.segments.unfinished_tasks or self._batch_finalizing(self.session)
        for previous in reversed(tuple(self._recent_sessions)):
            text = join_batch_text(previous.recognized)
            if not text:
                continue
            if previous is self.session and in_progress:
                label = "本次"
            else:
                past += 1
                label = "上" * past + "次"
            suffix = ""
            if not in_progress and past <= 4:
                chords = getattr(getattr(self, "hotkey", None), "history_labels", ("", "", "", ""))
                if past <= len(chords) and chords[past - 1]:
                    suffix = "  " + chords[past - 1]
            copy_session = Gtk.MenuItem(label=f"复制{label}优化文字（{menu_preview(text)}）{suffix}")
            copy_session.set_tooltip_text("复制对应记录的完整文字，包括曾尝试发送的段落")
            copy_session.set_sensitive(not self._batch_finalizing())
            copy_session.connect("activate", lambda _, chosen=text: self._copy_recognized_text(chosen))
            menu.append(copy_session)
            not_attempted = join_batch_text(previous.unsent_parts)
            if not_attempted:
                only_pending = Gtk.MenuItem(label=f"复制{label}待送达部分（{menu_preview(not_attempted)}）")
                only_pending.set_tooltip_text("仅复制本次未尝试自动投递的文字，不含已发送或发送未确认的片段。已经手动粘贴过的内容请勿重复。")
                only_pending.set_sensitive(not self._batch_finalizing())
                only_pending.connect("activate", lambda _, chosen=not_attempted: self._copy_recognized_text(chosen))
                menu.append(only_pending)
            if previous.delivered_batches:
                with previous.batch.lock:
                    edits = previous.late_edits.copy()
                if edits:
                    revised = tuple(replace(r, text=edits.get(r.job.ticket, r.text))
                                    for r in previous.delivered_batches)
                    candidate = previous.batch_draft(revised)
                if edits and candidate and candidate != text:
                    copy_late = Gtk.MenuItem(label=f"复制{label}后台润色稿（{menu_preview(candidate)}）")
                    copy_late.connect("activate", lambda _, chosen=candidate: self._copy_recognized_text(chosen))
                    menu.append(copy_late)
            reviewed = previous.review.copy_candidate()
            if reviewed is not None:
                candidate, _status = reviewed
                copy_review = Gtk.MenuItem(label=f"复制{label}整段复核候选（请先核对）")
                copy_review.set_tooltip_text("仅复制到剪贴板；不会修改已经输入或发送的内容")
                copy_review.connect("activate", lambda _, chosen=previous: self._copy_review_candidate(chosen))
                menu.append(copy_review)
        failed = self._prune_failed_audio()
        tape = self.recorder.replay() if hasattr(self, "recorder") else None
        if tape:
            scope = "最近一小时" if tape.base else "上次完整录音"
            replay = Gtk.MenuItem(label=f"本地重新识别{scope}（仅内存2分钟）")
            replay.set_tooltip_text("按原始录音重新识别，结果只供复制，不会重复粘贴或发给纠错模型")
            replay.set_sensitive(not self._asr_busy() and not self._batch_finalizing() and not self._asr_unloading)
            replay.connect("activate", lambda *_: self._retry_last_recording())
            menu.append(replay)
        if failed:
            retry = Gtk.MenuItem(label=f"本地重试未识别音频（{len(failed)}段，仅内存2分钟）")
            retry.set_sensitive(not self._asr_busy() and not self._asr_unloading)
            retry.connect("activate", lambda *_: self._retry_failed_audio())
            menu.append(retry)
        if failed or tape:
            clear = Gtk.MenuItem(label="清除本地重试录音")
            clear.connect("activate", lambda *_: self._clear_failed_audio())
            menu.append(clear)
        if self._recovered_text:
            copy_recovered = Gtk.MenuItem(label="复制恢复文字（请核对后手动粘贴）")
            copy_recovered.connect("activate", lambda *_: self._copy_recovered())
            menu.append(copy_recovered)
        learn = Gtk.MenuItem(label="记住一处纠错…")
        learn.connect("activate", lambda *_: self._learn())
        menu.append(learn)
        if self.session_active or self.segments.unfinished_tasks or self._batch_finalizing(self.session):
            cancel = Gtk.MenuItem(label="取消剩余听写 · Esc")
            cancel.connect("activate", lambda *_: self.cancel_recording())
            menu.append(cancel)
        menu.append(Gtk.SeparatorMenuItem())
        bubble = getattr(self, "bubble", None)

        def update_appearance(changes):
            self.prefs.update_settings({"companion": changes})
            if bubble is not None:
                bubble.apply_companion_settings(self.prefs.get().get("companion"))

        append_pet_menu(menu, bubble, self.prefs.get().get("companion"), update_appearance, gtk=Gtk)
        wake_cfg = normalize_wake_settings(self.prefs.get().get("wake_word"))
        wake_phrase = wake_cfg["phrases"][0]
        stop_part = f" / 结束：{wake_cfg['stop_phrases'][0]}" if wake_cfg["stop_phrases"] else ""
        wake_item = Gtk.CheckMenuItem(label=f"语音唤醒（{wake_phrase}{stop_part}）")
        wake_item.set_active(bool(wake_cfg["enabled"]))
        def _toggle_wake(item):
            self.prefs.update_settings({"wake_word": {"enabled": bool(item.get_active())}})
            self._sync_wake_settings()
        wake_item.connect("toggled", _toggle_wake)
        menu.append(wake_item)
        llm_cfg = self.prefs.get().get("llm_polish", {})
        llm_item = Gtk.CheckMenuItem(label="AI 大模型修正（按设置选择服务）")
        llm_item.set_active(bool(llm_cfg.get("enabled")))
        llm_item.connect(
            "toggled",
            lambda item: self.prefs.set_llm_enabled(item.get_active()),
        )
        menu.append(llm_item)
        settings = Gtk.MenuItem(label="设置…")
        settings.set_sensitive(not self._asr_busy() and not self._batch_finalizing() and not self._asr_unloading)
        settings.connect("activate", lambda *_: self._show_settings())
        menu.append(settings)
        edit_prefs = Gtk.MenuItem(label="高级配置（JSON）…")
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
            self._recovery_cancel.set()
            self._failed_audio.clear()
            self._recovered_text = ""
            for previous in self._recent_sessions:
                previous.review.invalidate()
                previous.pair.discard()
            self._recent_sessions.clear()
        if getattr(self, "field_focus", None):
            self.field_focus.close()
        self.session.cancelled.set()
        self.session.review.invalidate()
        self.session.pair.discard()
        for batch_session in tuple(getattr(self, "_batch_sessions", {}).values()):
            batch_session.cancelled.set()
            self._cancel_batch(batch_session)
        self.session.watch_stop.set()
        self.session.close_preview()
        self.session.close_draft_range()
        if getattr(self, "learner", None):
            self.learner.cancel()
        if getattr(self, "corpus", None):
            self.corpus.close()
        self.banner.hide_banner()
        guard = getattr(self, "_clipboard_guard", None)
        if guard is not None and guard.persistent:
            guard.leave_current()
        else:
            self._restore_clipboards()
        if getattr(self, "wake", None):
            self.wake.close()
        self.recorder.close()
        self.asr.close()
        self.x11.close()
        Gtk.main_quit()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local Voice AI desktop dictation bubble")
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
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
        default=None,
        help="ASR inference device (auto: configured selection policy and CPU fallback)",
    )
    parser.add_argument(
        "--hotkey",
        default=None,
        help="toggle hotkey chord, e.g. ctrl+alt, ctrl+space",
    )
    parser.add_argument(
        "--silence-ms",
        type=int,
        default=None,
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
        default=None,
        help="idle timeout in seconds before shutting down the ASR worker to free VRAM (0 disables, default 60)",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_arguments()
    if os.getenv("XDG_SESSION_TYPE", "x11").lower() != "x11" or not os.getenv("DISPLAY"):
        print("当前版本仅支持 X11 会话；Wayland 不允许通用的全局按键和文本注入。", file=sys.stderr)
        return 2
    instance = SingleInstance()
    try:
        instance.acquire()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    override = arguments.hotkey if arguments.hotkey is not None else os.getenv("DICTATION_HOTKEY")
    model_override=arguments.model or (Path(os.environ["ASR_MODEL"]) if os.getenv("ASR_MODEL") else None)
    device=arguments.asr_device or os.getenv("DICTATION_ASR_DEVICE")
    silence=arguments.silence_ms if arguments.silence_ms is not None else (int(os.environ["DICTATION_SILENCE_MS"]) if os.getenv("DICTATION_SILENCE_MS") else None)
    idle=arguments.asr_idle_seconds if arguments.asr_idle_seconds is not None else (int(os.environ["DICTATION_ASR_IDLE_SECONDS"]) if os.getenv("DICTATION_ASR_IDLE_SECONDS") else None)
    locks=tuple(k for k,v in (("asr_device",device),("silence_ms",silence),("asr_idle_seconds",idle)) if v is not None)
    application = DictationApplication(
        model_override or DEFAULT_MODEL,
        arguments.port,
        device or "auto",
        override if override is not None else "ctrl+alt",
        silence if silence is not None else SILENCE_SEGMENT_MS,
        arguments.prefs,
        idle if idle is not None else 60,
        hotkey_locked=override is not None,
        model_locked=model_override is not None,
        recording_locks=locks,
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
