"""Bounded, in-memory context and an optional copy-only full-utterance review.

A segment is not documented as user-confirmed: X11 only confirms dispatch.
This module never touches the clipboard, target window, history, or delivery.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from threading import Event, Lock, Thread
from collections import deque
import math
import queue
import re
import time
import unicodedata

from dictation_batch import join_text

MAX_CONTEXT_CHARS = 2400
MAX_FULL_CHARS = 4000
MAX_REVIEW_SEGMENTS = 128


@dataclass(frozen=True)
class ReviewSettings:
    context_chars: int
    final_review: bool
    final_review_wait_ms: int


def _bounded(value, default, lo, hi):
    try:
        n = float(value)
        return min(hi, max(lo, int(n))) if math.isfinite(n) else default
    except (ValueError, TypeError, OverflowError):
        return default


def review_settings(cfg) -> ReviewSettings:
    """A malformed value never expands disclosure or causes an unlimited wait."""
    return ReviewSettings(
        _bounded(cfg.get("context_chars", 800), 800, 0, MAX_CONTEXT_CHARS),
        cfg.get("enabled") is True and cfg.get("final_review") is True,
        _bounded(cfg.get("final_review_wait_ms", 15000), 15000, 3000, 30000),
    )


@dataclass(frozen=True)
class Segment:
    # The raw and rule drafts are local-only and are not sent to the LLM again.
    raw: str
    local: str
    final: str
    polish_status: str
    delivery: str

    @property
    def label(self):
        place = "已尝试输入" if self.delivery == "sent" else "仅暂存"
        source = (
            "模型候选已通过保护" if self.polish_status == "ok" else "识别／词典原稿"
        )
        return f"【{place}；{source}；未经用户核对】"


class SessionReview:
    """Own one instance per Session; never read recent_sessions for context."""

    def __init__(self):
        self._lock = Lock()
        self._recent = deque()
        self._recent_chars = 0
        self._whole = []
        self._whole_chars = 0
        self._overflow = False
        self._incomplete = False
        self._count = 0
        self._terms = []
        self._started = False
        self._candidate = None
        self._outcome = "not_requested"

    def record(self, raw, local, final, status, delivery, *, terms=()):
        if delivery not in ("sent", "saved") or not isinstance(final, str) or not final:
            return
        # One worker normally produces segments; protect against interleaving
        # and do not retain arbitrarily large ASR drafts in memory.
        item = Segment(
            str(raw)[-MAX_CONTEXT_CHARS:],
            str(local)[-MAX_CONTEXT_CHARS:],
            final[-MAX_FULL_CHARS:],
            str(status),
            delivery,
        )
        with self._lock:
            for term in terms:
                if (
                    isinstance(term, str)
                    and 0 < len(term) <= 64
                    and term not in self._terms
                    and len(self._terms) < 60
                ):
                    self._terms.append(term)
            self._count += 1
            self._candidate = None
            if self._started:
                self._outcome = "stale"
            self._recent.append(item)
            self._recent_chars += len(item.final) + len(item.label) + 1
            while len(self._recent) > 1 and (
                self._recent_chars > MAX_CONTEXT_CHARS
                or len(self._recent) > MAX_REVIEW_SEGMENTS
            ):
                old = self._recent.popleft()
                self._recent_chars -= len(old.final) + len(old.label) + 1
            self._whole_chars += len(final)
            if self._whole_chars > MAX_FULL_CHARS or self._count > MAX_REVIEW_SEGMENTS:
                self._overflow = True
                self._whole.clear()  # still have the original application's copy path
            if not self._overflow:
                self._whole.append(final)

    def recent(self, size):
        if size <= 0:
            return ""
        size = min(MAX_CONTEXT_CHARS, size)
        with self._lock:
            parts = [x.label + x.final for x in self._recent]
        return "\n".join(parts)[-size:]

    def mark_incomplete(self):
        with self._lock:
            self._incomplete = True
            self._candidate = None
            if self._started:
                self._outcome = "incomplete"

    def invalidate(self):
        """Discard any retained suggestion when the user cancels or clears history."""
        with self._lock:
            self._count += 1
            self._candidate = None
            self._outcome = "cancelled"
            self._started = True
            self._recent.clear()
            self._recent_chars = 0
            self._whole.clear()
            self._terms.clear()

    def snapshot(self):
        """Freeze exact text previously selected for delivery, never a partial document."""
        with self._lock:
            if self._started:
                return None
            self._started = True
            if self._incomplete:
                self._outcome = "incomplete"
                return None
            if self._overflow:
                self._outcome = "too_long"
                return None
            if not self._whole:
                self._outcome = "empty"
                return None
            self._outcome = "running"
            return self._count, tuple(self._whole), tuple(self._terms)

    def finish(self, generation, status, candidate=None):
        with self._lock:
            if generation != self._count or self._outcome != "running":
                return False
            self._outcome = status
            if status == "ok" and candidate:
                self._candidate = (candidate, status)
                return True
            return False

    def copy_candidate(self):
        with self._lock:
            return self._candidate

    @property
    def outcome(self):
        with self._lock:
            return self._outcome


def _compact(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def context_echo(context, original, candidate):
    """Reject a new copied fragment from prior context, permitting genuine repetition."""
    if not context or candidate == original:
        return False
    old, new = _compact(original), _compact(candidate)
    width = 10
    # Strip generated labels, not speech. Check across segment boundaries as well.
    previous = re.sub(r"【(?:已尝试输入|仅暂存)；[^】]{0,40}】", "", context)
    prior = _compact(previous)
    if len(prior) >= width:
        grams = {prior[i : i + width] for i in range(len(prior) - width + 1)}
        if any(
            new[i : i + width] in grams and new[i : i + width] not in old
            for i in range(len(new) - width + 1)
        ):
            return True
    # Short entire previous segment prepended/appended to the current segment.
    for part in previous.splitlines():
        part = _compact(part)
        if (
            4 <= len(part) < width
            and part not in old
            and (new.startswith(part) or new.endswith(part))
        ):
            return True
    return False


def full_review_safe(parts, candidate):
    """Conservative copy-candidate validation, retaining each segment's coverage."""
    from dictation_polish import safe_polish

    if not isinstance(candidate, str) or not parts:
        return False
    original = join_text(parts)
    if not safe_polish(original, candidate):
        return False
    before, after = _compact(original), _compact(candidate)
    if not before:
        return False
    match = SequenceMatcher(None, before, after, autojunk=False)
    # Reject large expansion/deletion/reorder; punctuation is not counted here.
    if match.ratio() < 0.80:
        return False
    ordered = match.get_matching_blocks()
    start = 0
    for part in parts:
        end = start + len(_compact(part))
        if end > start:
            covered = sum(
                max(0, min(end, block.a + block.size) - max(start, block.a))
                for block in ordered
            )
            # Local wording changes permitted; an entire vanished short segment is not.
            if covered / (end - start) < 0.65:
                return False
        start = end
    return True


def run_final_review(session_review, polisher, cfg, slots, cancelled=lambda: False):
    """Run outside the UI thread, with one immutable snapshot and a copy-only result.

    A full review never replays a segment or replaces an already-sent input.
    If a network worker returns after timeout/cancellation, nobody publishes it.
    """
    settings = review_settings(cfg)
    if not settings.final_review or cancelled():
        return "off"
    snapshot = session_review.snapshot()
    if snapshot is None:
        return session_review.outcome
    generation, parts, hotwords = snapshot
    if not slots.acquire(blocking=False):
        session_review.finish(generation, "busy")
        return "busy"
    finished = queue.Queue(maxsize=1)
    abandoned = Event()
    deadline = time.monotonic() + settings.final_review_wait_ms / 1000

    def worker():
        try:
            original = join_text(parts)
            result = polisher.review(
                original,
                cfg,
                hotwords=hotwords,
                deadline=deadline,
                cancelled=lambda: abandoned.is_set() or cancelled(),
            )
        except Exception:
            result = ("", "failed")
        finally:
            slots.release()
        finished.put(result)

    try:
        Thread(target=worker, name="dictation-full-review", daemon=True).start()
    except Exception:
        slots.release()
        session_review.finish(generation, "failed")
        return "failed"
    while True:
        if cancelled():
            abandoned.set()
            session_review.finish(generation, "cancelled")
            return "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            abandoned.set()
            session_review.finish(generation, "timeout")
            return "timeout"
        try:
            value = finished.get(timeout=min(0.05, remaining))
        except queue.Empty:
            continue
        if not isinstance(value, tuple) or len(value) != 2:
            value = ("", "failed")
        text, status = value
        if cancelled() or time.monotonic() >= deadline:
            abandoned.set()
            status = "cancelled" if cancelled() else "timeout"
        if status == "ok":
            if not full_review_safe(parts, text):
                status = "guarded"
            elif text == join_text(parts):
                status = "unchanged"
        if cancelled() or time.monotonic() >= deadline:
            abandoned.set()
            status = "cancelled" if cancelled() else "timeout"
        session_review.finish(generation, status, text if status == "ok" else None)
        return session_review.outcome


class RollingPair:
    """An uncommitted segment belongs to exactly one session.

    Only the transcriber pushes/replaces. Flush after that session's final
    queued work has completed; every taken item can be committed once.
    """

    def __init__(self):
        self._lock = Lock()
        self._pending = None

    def push(self, work):
        with self._lock:
            previous, self._pending = self._pending, work
            return previous

    def replace(self, expected, replacement):
        with self._lock:
            if self._pending is not expected:
                return False
            self._pending = replacement
            return True

    def peek(self):
        with self._lock:
            return self._pending

    def flush(self):
        with self._lock:
            previous, self._pending = self._pending, None
            return previous

    def discard(self):
        return self.flush()


def _boundary_move(a, b, a2, b2):
    """Refuse copying/moving the adjacent segment's beginning/end, even if short."""
    a, b, a2, b2 = map(_compact, (a, b, a2, b2))
    # Conservative: a moved boundary token is unacceptable even if full
    # utterance text is unchanged. Compare only newly changed boundaries.
    for n in range(1, min(24, len(b), len(a2)) + 1):
        p = b[:n]
        if a2.endswith(p) and not a.endswith(p) and not b2.startswith(p):
            return True
    for n in range(1, min(24, len(a), len(b2)) + 1):
        p = a[-n:]
        if b2.startswith(p) and not b.startswith(p) and not a2.endswith(p):
            return True
    return False


def pair_safe(previous, current, previous2, current2, earlier=""):
    """Both segments must pass, independently. One bad half rejects the pair."""
    from dictation_polish import safe_polish

    if not all(
        isinstance(s, str) and s.strip()
        for s in (previous, current, previous2, current2)
    ):
        return False
    if not safe_polish(previous, previous2) or not safe_polish(current, current2):
        return False
    for before, after in ((previous, previous2), (current, current2)):
        if (
            before[: len(before) - len(before.lstrip())]
            != after[: len(after) - len(after.lstrip())]
            or before[len(before.rstrip()) :] != after[len(after.rstrip()) :]
        ):
            return False
    if (
        _boundary_move(previous, current, previous2, current2)
        or context_echo(previous, current, current2)
        or context_echo(current, previous, previous2)
        or context_echo(earlier, previous, previous2)
        or context_echo(earlier, current, current2)
    ):
        return False
    # Refuse wholesale paraphrases or swaps of otherwise unprotected words.
    for before, after in ((previous, previous2), (current, current2)):
        x, y = _compact(before), _compact(after)
        if len(x) >= 8 and SequenceMatcher(None, x, y, autojunk=False).ratio() < 0.70:
            return False
    return True


def run_pair_review(
    polisher,
    previous,
    current,
    cfg,
    terms,
    *,
    previous_context="",
    slots,
    cancelled=lambda: False,
):
    """One shared per-segment latency budget. Returning late never mutates text."""
    if not cfg.get("enabled") or cancelled():
        return previous, current, "off" if not cancelled() else "cancelled", 0
    ms = _bounded(cfg.get("wait_ms", 1600), 1600, 0, 8000)
    if not ms or not slots.acquire(blocking=False):
        return previous, current, "skipped", 0
    started = time.monotonic()
    deadline = started + ms / 1000
    done = queue.Queue(maxsize=1)
    abandoned = Event()

    def run():
        try:
            result = polisher.polish_pair(
                previous,
                current,
                cfg,
                terms,
                context_text=previous_context,
                deadline=deadline,
                cancelled=lambda: abandoned.is_set() or cancelled(),
            )
        except Exception:
            result = (previous, current, "failed")
        finally:
            slots.release()
        done.put(result)

    try:
        Thread(target=run, name="dictation-pair-polish", daemon=True).start()
    except Exception:
        slots.release()
        return previous, current, "failed", 0
    while True:
        remaining = deadline - time.monotonic()
        if cancelled() or remaining <= 0:
            abandoned.set()
            return (
                previous,
                current,
                "cancelled" if cancelled() else "timeout",
                int((time.monotonic() - started) * 1000),
            )
        try:
            value = done.get(timeout=min(0.05, remaining))
        except queue.Empty:
            continue
        if not isinstance(value, tuple) or len(value) != 3:
            value = (previous, current, "failed")
        p, c, status = value
        if cancelled() or time.monotonic() >= deadline:
            abandoned.set()
            status = "cancelled" if cancelled() else "timeout"
        if status == "ok" and not pair_safe(previous, current, p, c, previous_context):
            status = "guarded"
        if status != "ok":
            p, c = previous, current
        return p, c, status, int((time.monotonic() - started) * 1000)
