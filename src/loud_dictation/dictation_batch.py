"""Bounded, session-scoped ASR draft accumulator: no UI, I/O or model calls."""
from __future__ import annotations
from dataclasses import dataclass
from threading import RLock
import re

DEFAULT_CHARS = 160
MIN_CHARS = 80
MAX_CHARS = 320
HARD_BATCH_CHARS = 480
PUNCTUATION = "。！？；，、.!?;,:：\n"
MAX_QUEUED = 4


def threshold(value):
    try:
        return min(MAX_CHARS, max(MIN_CHARS, int(value)))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_CHARS


def join_text(parts):
    """VAD cuts have no implicit whitespace. Avoid joining English words,
    but do not add blanks inside a visible URL/path or Chinese sentence."""
    out = ""
    for part in parts:
        if not part:
            continue
        if (out and re.search(r"[A-Za-z0-9_]$", out)
                and re.match(r"[A-Za-z0-9_]", part)
                and not re.search(r"(?:https?://|[/\\])[^\s，。！？]+$", out)):
            out += " "
        out += part
    return out


@dataclass(frozen=True)
class Piece:
    ordinal: int
    raw: str
    local: str
    terms: tuple = ()
    win: str = ""
    persist: bool = False
    source_offset: int = 0


@dataclass(frozen=True)
class Job:
    ticket: int
    pieces: tuple[Piece, ...]
    eligible: bool

    @property
    def raw(self):
        return join_text(p.raw for p in self.pieces)

    @property
    def local(self):
        return join_text(p.local for p in self.pieces)

    @property
    def terms(self):
        return tuple(dict.fromkeys(term for p in self.pieces for term in p.terms))


@dataclass(frozen=True)
class Result:
    job: Job
    text: str
    status: str
    ms: int = 0


class BatchSession:
    """Each piece is captured once; a ticket settles at most once.

    Only text is retained here. Audio stays in the opt-in corpus buffer.
    Results can finish out of order (e.g. queue-full raw fallback); only a
    sealed session with every terminal ticket can claim its final manuscript.
    """
    def __init__(self, chars=DEFAULT_CHARS):
        self.chars = threshold(chars)
        self.lock = RLock()
        self.pending = []
        self.jobs = {}
        self.results = {}
        self.offset = 0
        self.prior = ""
        self._last_ordinal = 0
        self.sealed = False
        self.cancelled = False
        self.claimed = False

    def _job(self):
        pieces, self.pending = tuple(self.pending), []
        job = Job(len(self.jobs), pieces,
                  max(len(join_text(p.raw for p in pieces)),
                      len(join_text(p.local for p in pieces))) <= HARD_BATCH_CHARS)
        self.jobs[job.ticket] = job
        return job

    def add(self, piece):
        with self.lock:
            if self.sealed or self.cancelled or piece.ordinal <= self._last_ordinal:
                return ()
            # Immutable raw offsets identify chunks, independent of edits.
            piece = Piece(piece.ordinal, piece.raw, piece.local, piece.terms,
                          piece.win, piece.persist, self.offset)
            self.offset += len(piece.raw)
            self._last_ordinal = piece.ordinal
            self.prior = join_text((self.prior, piece.raw))[-600:]
            jobs = []
            # Never slice an ASR source span/command to meet a character cap;
            # exceptionally long spans take a lossless unpolished path.
            proposed = (*self.pending, piece)
            # Never let the polisher smooth over an unresolved acoustic gap.
            if self.pending and (self.pending[-1].ordinal + 1 != piece.ordinal or
                                 max(len(join_text(p.raw for p in proposed)),
                                     len(join_text(p.local for p in proposed))) > HARD_BATCH_CHARS):
                jobs.append(self._job())
            self.pending.append(piece)
            n = sum(len(p.raw) for p in self.pending)
            if (n >= self.chars and self.pending[-1].local.rstrip().endswith(tuple(PUNCTUATION))
                    or n >= min(self.chars + 32, HARD_BATCH_CHARS)
                    or max(len(piece.raw), len(piece.local)) > HARD_BATCH_CHARS):
                jobs.append(self._job())
            return tuple(jobs)

    def seal(self):
        with self.lock:
            if self.cancelled or self.sealed:
                return ()
            self.sealed = True
            return (self._job(),) if self.pending else ()

    def resolve(self, result):
        with self.lock:
            ticket = result.job.ticket
            if (self.cancelled or self.claimed or self.jobs.get(ticket) is not result.job
                    or ticket in self.results):
                return False
            self.results[ticket] = result
            return True

    def local_results(self):
        """Snapshot the complete local manuscript, including already polished jobs."""
        with self.lock:
            return tuple(Result(job, job.local, "preview") for job in self.jobs.values())

    def take_ready(self, *, allow_local=False, use_preview=False):
        with self.lock:
            if self.cancelled or self.claimed or not self.sealed:
                return None
            if use_preview:
                self.results = {r.job.ticket: r for r in self.local_results()}
            elif allow_local:
                for ticket, job in self.jobs.items():
                    if ticket not in self.results:
                        self.results[ticket] = Result(job, job.local, "background")
            if len(self.jobs) != len(self.results):
                return None
            self.claimed = True
            out = tuple(self.results[i] for i in range(len(self.jobs)))
            expected = 0
            for result in out:
                for piece in result.job.pieces:
                    if piece.source_offset != expected:
                        raise RuntimeError("batch source coverage mismatch")
                    expected += len(piece.raw)
            if expected != self.offset:
                raise RuntimeError("batch source coverage mismatch")
            return out

    def get_prior(self):
        with self.lock:
            return self.prior

    def release_payload(self):
        with self.lock:
            if self.claimed or self.cancelled:
                self.pending.clear()
                self.jobs.clear()
                self.results.clear()
                self.prior = ""

    def cancel(self):
        with self.lock:
            self.cancelled = True
            self.pending.clear()
            self.jobs.clear()
            self.results.clear()
            self.prior = ""


def ordered_draft(results, expected, missing, recovered=None, include_placeholders=True):
    """Preserve each accepted batch once, with failures at their true positions."""
    if not results and not recovered:
        return ""
    parts = []
    cursor = 1
    recovered = recovered or {}
    def fill(stop):
        nonlocal cursor
        while cursor < stop:
            if cursor in missing:
                replacement = recovered.get(cursor)
                if replacement:
                    parts.append(replacement)
                elif include_placeholders:
                    parts.append(f"【第{cursor}段未识别】")
            cursor += 1
    for result in results:
        fill(result.job.pieces[0].ordinal)
        parts.append(result.text)
        cursor = result.job.pieces[-1].ordinal + 1
    fill(expected + 1)
    return join_text(parts)
