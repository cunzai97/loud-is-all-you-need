"""Explicit-session PCM coverage and offline retry helpers. No disk or network I/O."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_BYTES = 640
MAX_FRAMES = 25_000 // FRAME_MS
# Bound replay RAM even if recording was left on overnight. Live transcription
# continues; the UI must distinguish an evicted prefix from a complete replay.
REPLAY_FRAMES = 60 * 60 * 1000 // FRAME_MS


@dataclass(frozen=True)
class Span:
    start: int  # inclusive 20 ms frame index after the record key
    end: int    # exclusive
    rescued: bool = False


def boosted(pcm):
    """A bounded gain on the inference copy only. Never change stored samples."""
    samples = np.frombuffer(pcm, "<i2").astype(np.float32)
    peak = np.max(np.abs(samples), initial=0)
    if not 0 < peak < 6000:
        return pcm
    return (samples * min(8.0, 6000 / peak)).astype("<i2").tobytes()


def weak_spans(pcm):
    """Re-scan only uncovered audio with a higher-gain, independent VAD.

    Require multiple modulated frames above the local floor: neither nonzero
    PCM, a loud impulse nor the VAD hangover alone establishes speech.
    """
    n = len(pcm) // FRAME_BYTES
    if n < 4:
        return []
    try:
        import webrtcvad
    except ImportError:
        return []
    x = np.frombuffer(pcm, "<i2", count=n*320).reshape(n, 320).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(x*x, axis=1))
    if energy.max() < 32:
        return []
    floor = max(20., min(120., float(np.percentile(energy, 20)) * 1.65))
    vad = webrtcvad.Vad(2)
    probe = np.clip(x * 8, -32768, 32767).astype("<i2")
    hits = [i for i in range(n) if vad.is_speech(probe[i].tobytes(), SAMPLE_RATE)
            and energy[i] >= floor]
    runs = []
    for i in hits:
        if not runs or i - runs[-1][-1] > 12:
            runs.append([])
        runs[-1].append(i)
    spans = []
    for run in runs:
        if len(run) < 4 or not any(b-a <= 6 for a, b in zip(run, run[3:])):
            continue
        levels = energy[run]
        if levels.max() < 1.45 * levels.min():
            continue
        start, end = max(0, run[0]-12), min(n, run[-1]+16)
        if spans and start <= spans[-1][1]:
            start = spans.pop()[0]
        spans.append((start, end))
    return spans


def split_pcm(pcm, *, halves=False):
    """Split on a low-energy frame near the target, without overlap or loss."""
    n = len(pcm) // FRAME_BYTES
    pos = 0
    while n - pos > MAX_FRAMES or (halves and not pos and n >= 20):
        target = (pos+n)//2 if n-pos <= MAX_FRAMES else pos + MAX_FRAMES - 15
        margin = 20 if n-pos > MAX_FRAMES else 5
        lo, hi = max(pos+5, target-15), min(n-margin, target+15)
        frames = np.frombuffer(pcm, "<i2", count=(hi-lo+1)*320,
                               offset=lo*FRAME_BYTES).reshape(-1, 320).astype(np.float32)
        levels = np.mean(frames*frames, axis=1)
        cut = lo + min(range(len(levels)), key=lambda i: (levels[i], abs(lo+i-target)))
        yield bytes(pcm[pos*FRAME_BYTES:cut*FRAME_BYTES])
        pos = cut
    if pos*FRAME_BYTES < len(pcm):
        yield bytes(pcm[pos*FRAME_BYTES:])


class CaptureTape:
    """One contiguous copy of post-key audio, with a monotonic coverage cursor."""
    def __init__(self):
        self.pcm = bytearray()
        self.base = self.cursor = self.rescued = self.submitted = 0

    @property
    def end(self):
        return self.base + len(self.pcm)//FRAME_BYTES

    def append(self, frame):
        self.pcm.extend(frame)
        if len(self.pcm) > REPLAY_FRAMES*FRAME_BYTES:
            # Evict only audio already examined. Keep offset coordinates absolute.
            drop = min(MAX_FRAMES, self.cursor-self.base)
            if drop > 0:
                del self.pcm[:drop*FRAME_BYTES]
                self.base += drop

    def gaps_until(self, end):
        """Yield earlier missing utterances before a later normal segment."""
        while self.cursor < end:
            start = self.cursor
            self.cursor = min(end, start+MAX_FRAMES)
            block = bytes(self.pcm[(start-self.base)*FRAME_BYTES:(self.cursor-self.base)*FRAME_BYTES])
            try:
                spans = weak_spans(block)
            except Exception as exc:
                # An optional second pass must never stop the microphone.
                print(f"[dictation] gap detection failed: {type(exc).__name__}", flush=True)
                continue
            for left, right in spans:
                self.rescued += 1
                self.submitted += right-left
                yield block[left*FRAME_BYTES:right*FRAME_BYTES], Span(start+left, start+right, True)

    def accept(self, pcm, prior_bytes, trimmed_frames):
        end = self.end - trimmed_frames
        start = end - (len(pcm)-prior_bytes)//FRAME_BYTES
        if start < self.cursor:
            raise ValueError("overlapping recognition spans")
        yield from self.gaps_until(start)
        self.cursor = end
        self.submitted += end-start
        yield pcm, Span(start, end)
