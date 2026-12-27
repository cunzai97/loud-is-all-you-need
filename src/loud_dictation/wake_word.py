"""Local CPU Chinese wake-word and stop-phrase engine backed by sherpa-onnx KWS."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import re
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np

from slash_paths import app_data_dir

SAMPLE_RATE = 16000
DEFAULT_MODEL_NAME = "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
DEFAULT_WAKE_PHRASES = ("小鱼在吗",)
DEFAULT_STOP_PHRASES = ("好了小鱼",)
# Quiet syllables can fall out of the default four-path beam before the
# trigger threshold is evaluated. Idle listening needs fewer paths than stop.
WAKE_PATHS = 8
STOP_PATHS = 16

DEFAULT_WAKE_PREFS: dict[str, Any] = {
    "enabled": False,
    "phrases": list(DEFAULT_WAKE_PHRASES),
    "stop_phrases": list(DEFAULT_STOP_PHRASES),
    "threshold": 0.25,
    "score": 1.5,
    "silence_stop_ms": 30000,
    "no_speech_timeout_ms": 30000,
    "play_sound": True,
    "auto_enter": False,
    "model_dir": "",
}

_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:'\"“”‘’()（）\[\]【】—\-_]+")
_TRAILING_PUNCT_RE = re.compile(r"[\s，。！？、；：,.!?;:~～…]+$")


def _clean_phrase_list(raw: Any, fallback: Sequence[str], *, allow_empty: bool) -> list[str]:
    if isinstance(raw, str):
        items = re.split(r"[\n,;；，]+", raw)
    elif isinstance(raw, list):
        items = [str(x) for x in raw]
    else:
        items = list(fallback)
    phrases: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = _PUNCT_RE.sub("", str(item).strip())
        if not cleaned or cleaned in seen:
            continue
        if 2 <= len(cleaned) <= 16:
            seen.add(cleaned)
            phrases.append(cleaned)
    if not phrases and not allow_empty:
        return list(fallback)
    return phrases[:8]


def normalize_wake_settings(raw: Any, *, reject_overlap: bool = False) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    phrases = _clean_phrase_list(
        data.get("phrases", DEFAULT_WAKE_PREFS["phrases"]),
        DEFAULT_WAKE_PHRASES,
        allow_empty=False,
    )
    if "stop_phrases" in data:
        stop_phrases = _clean_phrase_list(data.get("stop_phrases"), (), allow_empty=True)
    else:
        stop_phrases = list(DEFAULT_STOP_PHRASES)
    wake_set = set(phrases)
    if reject_overlap and (overlap := wake_set.intersection(stop_phrases)):
        raise ValueError(f"唤醒词和结束词不能相同：{', '.join(sorted(overlap))}")
    stop_phrases = [p for p in stop_phrases if p not in wake_set]

    def _float(key: str, default: float, lo: float, hi: float) -> float:
        try:
            return max(lo, min(hi, float(data.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            return default

    def _int(key: str, default: int, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(data.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            return default

    threshold = round(_float("threshold", 0.25, 0.05, 0.85), 3)
    # Keep legacy custom thresholds. Only the stock stop phrase has been
    # calibrated at 0.20, and an explicit stop threshold always takes priority.
    stop_default = 0.20 if threshold == 0.25 and tuple(stop_phrases) == DEFAULT_STOP_PHRASES else threshold
    return {
        "enabled": bool(data.get("enabled", False)),
        "phrases": phrases,
        "stop_phrases": stop_phrases,
        "threshold": threshold,
        "stop_threshold": round(_float("stop_threshold", stop_default, 0.05, 0.85), 3),
        "score": round(_float("score", 1.5, 0.2, 4.0), 2),
        "silence_stop_ms": _int("silence_stop_ms", 30000, 2000, 120000),
        "no_speech_timeout_ms": _int("no_speech_timeout_ms", 30000, 3000, 120000),
        "play_sound": bool(data.get("play_sound", True)),
        "auto_enter": data.get("auto_enter") is True,
        "model_dir": str(data.get("model_dir", "") or "").strip(),
    }


def default_kws_model_dir() -> Path:
    return app_data_dir() / "models" / "kws" / DEFAULT_MODEL_NAME


@dataclass(frozen=True)
class KWSModelFiles:
    directory: Path
    tokens: Path
    encoder: Path
    decoder: Path
    joiner: Path


def _pick_file(directory: Path, patterns: tuple[str, ...]) -> Path | None:
    for pattern in patterns:
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[0]
    return None


def resolve_kws_model(configured_dir: str = "") -> KWSModelFiles | None:
    candidates: list[Path] = []
    if configured_dir:
        candidates.append(Path(configured_dir).expanduser())
    candidates.append(default_kws_model_dir())
    kws_root = app_data_dir() / "models" / "kws"
    if kws_root.is_dir():
        for entry in sorted(kws_root.iterdir()):
            if entry.is_dir() and entry not in candidates:
                candidates.append(entry)

    for directory in candidates:
        if not directory.is_dir():
            continue
        tokens = directory / "tokens.txt"
        encoder = _pick_file(
            directory,
            (
                "encoder-*chunk-8*.int8.onnx",
                "encoder-*.int8.onnx",
                "encoder-*chunk-8*.onnx",
                "encoder-*.onnx",
            ),
        )
        decoder = _pick_file(
            directory,
            (
                "decoder-*chunk-8*.onnx",
                "decoder-*.onnx",
            ),
        )
        joiner = _pick_file(
            directory,
            (
                "joiner-*chunk-8*.int8.onnx",
                "joiner-*.int8.onnx",
                "joiner-*chunk-8*.onnx",
                "joiner-*.onnx",
            ),
        )
        if tokens.is_file() and encoder and decoder and joiner:
            return KWSModelFiles(directory, tokens, encoder, decoder, joiner)
    return None


def load_valid_tokens(tokens_path: Path) -> set[str]:
    valid: set[str] = set()
    for line in tokens_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            valid.add(parts[0])
    return valid


def phrase_to_tokens(phrase: str, valid_tokens: set[str]) -> list[str]:
    """Convert a Chinese wake/stop phrase into sherpa-onnx Zipformer pinyin tokens."""
    from pypinyin import Style, pinyin

    cleaned = _PUNCT_RE.sub("", phrase.strip())
    if not cleaned:
        raise ValueError("提示词不能为空")
    if any("a" <= ch.lower() <= "z" for ch in cleaned):
        raise ValueError(f"当前中文语音提示词暂仅支持汉字：{phrase}")

    initials = pinyin(cleaned, style=Style.INITIALS, strict=False, errors="exception")
    finals = pinyin(cleaned, style=Style.FINALS_TONE, strict=False, errors="exception")
    tokens: list[str] = []
    for (init,), (fin,) in zip(initials, finals):
        if init:
            tokens.append(init)
        tokens.append(fin)
    missing = [tok for tok in tokens if tok not in valid_tokens]
    if missing:
        raise ValueError(f"提示词“{phrase}”含模型不支持的音素：{', '.join(missing)}")
    return tokens


def build_keywords_text(
    phrases: Sequence[str],
    valid_tokens: set[str],
    *,
    stop_phrases: Sequence[str] = (),
    score: float = 1.5,
    threshold: float = 0.25,
) -> str:
    lines: list[str] = []
    wake_seen: set[str] = set()
    for phrase in phrases:
        cleaned = _PUNCT_RE.sub("", phrase.strip())
        if not cleaned or cleaned in wake_seen:
            continue
        wake_seen.add(cleaned)
        toks = phrase_to_tokens(cleaned, valid_tokens)
        lines.append(f"{' '.join(toks)} :{score:.2f} #{threshold:.2f} @wake:{cleaned}")
    for phrase in stop_phrases:
        cleaned = _PUNCT_RE.sub("", phrase.strip())
        if not cleaned or cleaned in wake_seen:
            continue
        toks = phrase_to_tokens(cleaned, valid_tokens)
        lines.append(f"{' '.join(toks)} :{score:.2f} #{threshold:.2f} @stop:{cleaned}")
    if not lines:
        raise ValueError("至少需要一个有效中文唤醒词")
    return "\n".join(lines) + "\n"


# These ASR variants can also be ordinary names or part of a longer word.
# Only accept them as a separate command, never as bare names or KWS aliases.
_BOUNDARY_STOP_VARIANTS = ("好的小鱼", "好的小雨", "好了小玉", "好了小云")


def _stop_spellings(phrase: str) -> tuple[str, ...]:
    if phrase == "好了小鱼":
        return ("好了小鱼", "好了小雨", *_BOUNDARY_STOP_VARIANTS)
    return (phrase,)


def possible_stop_prefix(text: str, phrases: Sequence[str]) -> bool:
    """A hard segment cut can leave half a command in the previous piece."""
    compact = _PUNCT_RE.sub("", text[-48:])
    return any(compact.endswith(word[:n]) for phrase in phrases
               for word in _stop_spellings(phrase) for n in range(1, len(word) + 1))


def strip_trailing_stop_phrase(text: str, stop_phrases: Sequence[str]) -> str:
    """Only for a confirmed KWS stop. Preserve quotes and body punctuation."""
    if not text or not stop_phrases:
        return text
    words = {word for phrase in stop_phrases
             for word in _stop_spellings(_PUNCT_RE.sub("", phrase)) if word}
    if not words:
        return text
    sep = r"[\s，。！？、；：,.!?;:~～…]*"
    # Do not skip quotes, brackets, code delimiters, etc. across a match.
    pattern = "|".join(sep.join(map(re.escape, word)) for word in sorted(words, key=len, reverse=True))
    suffix = re.compile(f"(?:{pattern})$")
    body = text
    while True:
        tail = _TRAILING_PUNCT_RE.sub("", body)
        match = suffix.search(tail)
        if not match:
            return body
        before = tail[:match.start()]
        spelling = _PUNCT_RE.sub("", match.group())
        if (before and spelling in _BOUNDARY_STOP_VARIANTS
                and spelling not in stop_phrases and not _TRAILING_PUNCT_RE.search(before)):
            return body
        body = before.rstrip(" \t\r\n，,、")
        # Repeated attempts can survive in one transcript.
        if not before or not _TRAILING_PUNCT_RE.search(before):
            return body


def kws_runtime_status(configured_dir: str = "") -> tuple[bool, str]:
    """Check whether sherpa-onnx and a Chinese KWS model are ready (no model load)."""
    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        return False, "未安装 sherpa-onnx（需在 .venv 中安装）"
    try:
        import pypinyin  # noqa: F401
    except ImportError:
        return False, "未安装 pypinyin（无法转换中文提示词）"
    model = resolve_kws_model(configured_dir)
    if model is None:
        return False, f"未找到 KWS 模型（默认路径：{default_kws_model_dir()}）"
    return True, f"就绪 · {model.directory.name}"


class WakeWordEngine:
    """Independent wake and stop decoders. Only the active mode consumes audio."""

    def __init__(
        self,
        on_trigger: Callable[[str], None],
        *,
        on_stop_trigger: Callable[[str], None] | None = None,
        on_status: Callable[[str, str], None] | None = None,
        cooldown_seconds: float = 1.6,
    ) -> None:
        self.on_trigger = on_trigger
        self.on_stop_trigger = on_stop_trigger
        self.on_status = on_status
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.RLock()
        self._queue: queue.Queue[tuple[int, int, bytes] | None] = queue.Queue(maxsize=120)
        self._frame_seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._settings = normalize_wake_settings(DEFAULT_WAKE_PREFS)
        self._mode = "wake"  # "wake" | "stop" | "paused"
        self._mode_gen = 0
        self._last_fire = {"wake": float("-inf"), "stop": float("-inf")}
        self._config_gen = 0
        self._applied_key: tuple[Any, ...] | None = None
        self.status = "disabled"
        self.detail = ""

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def armed(self) -> bool:
        with self._lock:
            return self._settings["enabled"] and self.status == "listening" and self._mode == "wake"

    @property
    def stop_armed(self) -> bool:
        with self._lock:
            return (
                self._settings["enabled"]
                and bool(self._settings["stop_phrases"])
                and self.status in ("listening", "stop_listening")
                and self._mode == "stop"
            )

    @property
    def enabled(self) -> bool:
        with self._lock:
            return bool(self._settings["enabled"])

    @property
    def primary_phrase(self) -> str:
        with self._lock:
            return self._settings["phrases"][0]

    @property
    def primary_stop_phrase(self) -> str:
        with self._lock:
            return self._settings["stop_phrases"][0] if self._settings["stop_phrases"] else ""

    def _emit_status(self, status: str, detail: str = "") -> None:
        with self._lock:
            changed = (status != self.status) or (detail != self.detail)
            self.status = status
            self.detail = detail
        if changed and self.on_status is not None:
            try:
                self.on_status(status, detail)
            except Exception:
                pass

    def configure(self, raw_settings: dict[str, Any] | None) -> None:
        cfg = normalize_wake_settings(raw_settings)
        key = (
            cfg["enabled"],
            tuple(cfg["phrases"]),
            tuple(cfg["stop_phrases"]),
            cfg["threshold"],
            cfg["stop_threshold"],
            cfg["score"],
            cfg["model_dir"],
        )
        with self._lock:
            self._settings = cfg
            if key == self._applied_key and (not cfg["enabled"] or (self._thread and self._thread.is_alive())):
                return
            self._applied_key = key
            self._config_gen += 1
        if not cfg["enabled"]:
            self.stop()
            self._emit_status("disabled", "")
            return
        self._restart_worker()

    def set_mode(self, mode: str) -> None:
        if mode not in ("wake", "stop", "paused"):
            mode = "paused"
        with self._lock:
            prev = self._mode
            self._mode = mode
            if prev != mode:
                self._mode_gen += 1
                self._drain_queue()
            enabled = bool(self._settings["enabled"])
            has_stop = bool(self._settings["stop_phrases"])
            cur_status = self.status
        if enabled and cur_status in ("listening", "stop_listening", "paused"):
            if mode == "wake":
                self._emit_status("listening", self.detail)
            elif mode == "stop" and has_stop:
                self._emit_status("stop_listening", self.detail)
            else:
                self._emit_status("paused", self.detail)

    def set_paused(self, paused: bool) -> None:
        self.set_mode("paused" if paused else "wake")

    def feed_pcm(self, chunk: bytes, *, active: bool = False) -> None:
        """Called from the audio capture thread: strictly non-blocking."""
        if not chunk:
            return
        with self._lock:
            if not self._settings["enabled"]:
                return
            if self.status not in ("listening", "stop_listening"):
                return
            if active:
                if self._mode != "stop" or not self._settings["stop_phrases"]:
                    return
            elif self._mode != "wake":
                return
            self._frame_seq += 1
            frame = (self._mode_gen, self._frame_seq, chunk)
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                # Retain the newest contiguous audio even under CPU pressure.
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                self._queue.put_nowait(frame)

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _restart_worker(self) -> None:
        self.stop()
        with self._lock:
            self._stop = threading.Event()
            stop_event = self._stop
            gen = self._config_gen
            cfg = dict(self._settings)
        self._drain_queue()
        self._emit_status("loading", "正在加载本地语音唤醒模型…")
        thread = threading.Thread(
            target=self._run,
            args=(stop_event, gen, cfg),
            name="dictation-wake-word",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def _run(self, stop_event: threading.Event, gen: int, cfg: dict[str, Any]) -> None:
        try:
            import sherpa_onnx

            model = resolve_kws_model(cfg["model_dir"])
            if model is None:
                self._emit_status("unavailable", f"未找到 KWS 模型：{default_kws_model_dir()}")
                return
            valid_tokens = load_valid_tokens(model.tokens)

            def make_spotter(wake, stop, paths):
                keywords = build_keywords_text(
                    wake, valid_tokens, stop_phrases=stop,
                    score=cfg["score"], threshold=cfg["stop_threshold"] if stop else cfg["threshold"],
                )
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", prefix="loud-kws-", suffix=".txt"
                ) as fh:
                    fh.write(keywords)
                    fh.flush()
                    return sherpa_onnx.KeywordSpotter(
                        tokens=str(model.tokens), encoder=str(model.encoder),
                        decoder=str(model.decoder), joiner=str(model.joiner),
                        num_threads=1, keywords_file=fh.name, provider="cpu",
                        max_active_paths=paths, num_trailing_blanks=1,
                    )

            spotters = {"wake": make_spotter(cfg["phrases"], (), WAKE_PATHS)}
            if cfg["stop_phrases"]:
                spotters["stop"] = make_spotter((), cfg["stop_phrases"], STOP_PATHS)
        except ImportError as exc:
            self._emit_status("unavailable", f"缺少依赖：{exc.name or exc}")
            return
        except Exception as exc:
            self._emit_status("error", f"唤醒引擎启动失败：{exc}")
            return

        if stop_event.is_set() or gen != self._config_gen:
            return
        stream_gen = last_seq = -1
        print(f"[dictation] KWS ready wake={WAKE_PATHS}/{cfg['threshold']} "
              f"stop={STOP_PATHS if cfg['stop_phrases'] else 0}/{cfg['stop_threshold']} "
              f"score={cfg['score']} silence_ms={cfg['silence_stop_ms']} "
              f"auto_enter={int(cfg['auto_enter'])}", flush=True)
        summary = " · ".join(cfg["phrases"])
        if cfg["stop_phrases"]:
            summary += f" / 结束：{'·'.join(cfg['stop_phrases'])}"
        with self._lock:
            cur_mode = self._mode
        if cur_mode == "wake":
            self._emit_status("listening", summary)
        elif cur_mode == "stop" and cfg["stop_phrases"]:
            self._emit_status("stop_listening", summary)
        else:
            self._emit_status("paused", summary)

        while not stop_event.is_set() and gen == self._config_gen:
            try:
                item = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            if item is None:
                break
            epoch, seq, pcm = item
            with self._lock:
                mode = self._mode
                if epoch != self._mode_gen or mode not in spotters:
                    continue
            if epoch != stream_gen or seq != last_seq + 1:
                # A reset after a hit need not discard queued feature frames.
                # A fresh stream isolates each recording, including rapid toggles.
                spotter = spotters[mode]
                stream = spotter.create_stream()
                stream_gen = epoch
            last_seq = seq
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            stream.accept_waveform(SAMPLE_RATE, samples)
            while spotter.is_ready(stream):
                spotter.decode_stream(stream)
                hit = spotter.get_result(stream)
                if not hit:
                    continue
                kind, _, phrase = hit.lstrip("@").partition(":")
                spotter.reset_stream(stream)
                with self._lock:
                    if epoch != self._mode_gen or stop_event.is_set() or gen != self._config_gen:
                        break
                    if kind != mode or not phrase:
                        continue
                    now = time.monotonic()
                    if now - self._last_fire[kind] < self.cooldown_seconds:
                        continue
                    self._last_fire[kind] = now
                    self._drain_queue()
                cb = self.on_trigger if kind == "wake" else self.on_stop_trigger
                if cb is not None:
                    try:
                        cb(phrase)
                    except Exception:
                        pass
                break

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            thread = self._thread
            self._thread = None
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._drain_queue()

    def close(self) -> None:
        self.stop()
        self._emit_status("disabled", "")
