"""Bounded Qwen ASR final decoding. No model or torch imports (stub-testable)."""
from __future__ import annotations

import math
import time


def decode_budget(audio_seconds, preview=False):
    if preview:
        return 48
    # Preserve the existing short-utterance budget. Longer input may legitimately
    # generate more tokens, especially mixed-language technical speech.
    return min(512, max(256, math.ceil(audio_seconds * 12 / 32) * 32))


def eos_ids(model):
    generation = getattr(model, "generation_config", None)
    config = getattr(model, "config", None)
    value = getattr(generation, "eos_token_id", None)
    if value is None:
        value = getattr(config, "eos_token_id", None)
    if value is None:
        value = getattr(getattr(config, "text_config", None), "eos_token_id", None)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, int):
        return {value}
    return set(value or [])


def bounded_generate(model, inputs, audio_seconds, preview=False):
    """Return generated-only tokens and technical metadata.

    Qwen3ASRForConditionalGeneration uses decoder-only GenerationMixin.generate,
    whose returned tensor contains input_ids followed by new tokens. No scores,
    activations or logits retained. Retry at most once and only on length hit.
    """
    prompt_length = inputs["input_ids"].shape[1]
    eos = eos_ids(model)
    budget = decode_budget(audio_seconds, preview)
    attempts = []
    started = time.monotonic()
    for _ in range(2):
        output = model.generate(**inputs, max_new_tokens=budget, return_dict_in_generate=False)
        generated = output[:, prompt_length:]
        count = int(generated.shape[1])
        ended = bool(count and int(generated[0, -1]) in eos)
        hit = count >= budget and not ended
        attempts.append({"budget": budget, "tokens": count, "eos": ended,
                         "eos_known": bool(eos), "length_hit": hit})
        # Drop output before retry; model.generate has already freed transient
        # cache and only the small sequence tensor remains.
        if preview or not hit or budget >= 512:
            break
        budget = 512
    return generated, {"attempts": attempts, "tokens": count, "eos": ended,
                       "truncated": hit, "decode_ms": round((time.monotonic() - started) * 1000, 1)}
