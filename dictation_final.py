"""Final local ASR outcome and bounded retry policy; never stores audio or text."""
from __future__ import annotations

from dataclasses import dataclass
import urllib.error
import numpy as np
from dictation_polish import echoes_terms
from dictation_capture import split_pcm


@dataclass(frozen=True)
class FinalResult:
    text: str
    outcome: str
    attempts: int
    first_outcome: str
    stats: dict


def pcm_stats(pcm: bytes) -> dict:
    samples = np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768
    if not len(samples):
        return {"audio_ms": 0, "rms": 0.0, "peak": 0.0, "active_ms": 0, "digital_silence": True, "low_level_short": True}
    energy = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))
    n = len(samples) // 320
    frames = samples[:n * 320].reshape(n, 320)
    active_ms = int(np.sum(np.sqrt(np.mean(frames * frames, axis=1)) >= .0045)) * 20 if n else 0
    return {"audio_ms": round(len(samples) / 16, 1), "rms": round(energy, 6),
            "peak": round(peak, 6), "active_ms": active_ms, "digital_silence": not bool(peak),
            "low_level_short": len(samples) <= 32000 and energy < .0045}


def exception_reason(exc: Exception) -> str:
    # Do not log raw HTTP response bodies, prompts, paths or arbitrary exception text.
    if "ASR_TRUNCATED" in str(exc):
        return "truncated"
    if isinstance(exc, (TimeoutError, InterruptedError)) or isinstance(getattr(exc, "reason", None), TimeoutError):
        return "timeout"
    cause = exc if isinstance(exc, urllib.error.HTTPError) else exc.__cause__
    if isinstance(cause, urllib.error.HTTPError):
        return f"http_{cause.code}"
    if isinstance(exc, (OSError, urllib.error.URLError)):
        return "transport"
    return "exception_" + type(exc).__name__


def recognize_final(asr, pcm, context, hints, prior, cancelled, *, repair=False) -> FinalResult:
    """Retry at most once on the same owned local worker, without prompt bias.

    Never infer silence from RMS alone. Exact zero PCM is silence; a faint short
    nonzero clip that returned no text is uncertain and kept for explicit recovery,
    not amplified or auto-inserted (speech/noise cannot be inferred from energy).
    """
    stats = pcm_stats(pcm)
    def result(text, outcome, attempts, first):
        return FinalResult(text, outcome, attempts, first, stats)
    if cancelled():
        return result("", "cancelled", 0, "cancelled")
    if len(pcm) % 2:
        return result("", "invalid_pcm", 0, "invalid_pcm")
    if stats["digital_silence"]:
        return result("", "digital_silence", 0, "digital_silence")
    try:
        raw = asr.transcribe(pcm, context_text=context).strip()
        first = "echo" if echoes_terms(raw, hints, prior) else ("ok" if raw else "empty")
    except Exception as exc:
        raw = ""
        first = exception_reason(exc)
    if cancelled():
        return result("", "cancelled", 1, first)
    if first == "ok":
        return result(raw, "ok", 1, first)
    if first == "empty" and stats["low_level_short"] and stats["active_ms"] < 60:
        return result("", "empty_low_level_short", 1, first)
    # Never replay a timeout into a possibly busy worker. On a length hit
    # only a shorter input can help; accept the replacement only as a whole.
    if repair and first == "truncated" and stats["audio_ms"] >= 2000:
        from dictation_batch import join_text
        parts = []
        for attempt, part in enumerate(split_pcm(pcm, halves=True), 2):
            if cancelled():
                return result("", "cancelled", attempt-1, first)
            try:
                text = asr.retry_final(part).strip()
            except Exception as exc:
                return result("", exception_reason(exc), attempt, first)
            if not text or echoes_terms(text, hints):
                return result("", "truncated", attempt, first)
            parts.append(text)
        if cancelled():
            return result("", "cancelled", len(parts)+1, first)
        return result(join_text(parts), "ok", len(parts)+1, first)
    retryable = {"empty", "echo", "transport", "http_502", "http_503", "http_504"}
    if repair:
        retryable.update(("exception_RuntimeError", "http_500"))
    if first not in retryable:
        return result("", first, 1, first)
    try:
        raw = asr.retry_final(pcm).strip()
        outcome = "echo" if echoes_terms(raw, hints) else ("ok" if raw else "empty")
    except Exception as exc:
        raw = ""
        outcome = exception_reason(exc)
    if cancelled():
        return result("", "cancelled", 2, first)
    return result(raw if outcome == "ok" else "", outcome, 2, first)
