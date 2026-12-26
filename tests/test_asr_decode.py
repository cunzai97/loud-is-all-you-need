"""Generation length/EOS tests with numpy stubs, no Torch/GPU/service."""
from types import SimpleNamespace
import numpy as np
from workers.asr_decode import bounded_generate, decode_budget


class Stub:
    def __init__(self, outcomes):
        self.generation_config = SimpleNamespace(eos_token_id=[11, 12])
        self.outcomes = iter(outcomes)
        self.calls = []

    def generate(self, input_ids, max_new_tokens, return_dict_in_generate):
        self.calls.append(max_new_tokens)
        assert not return_dict_in_generate
        n, eos = next(self.outcomes)
        tail = np.ones((1, n), dtype=int)
        if eos:
            tail[0, -1] = eos
        return np.concatenate((input_ids, tail), axis=1)


def run(outcomes, seconds=1, preview=False):
    model = Stub(outcomes)
    tail, meta = bounded_generate(model, {"input_ids": np.array([[11, 0, 12]])}, seconds, preview)
    return model.calls, tail, meta


def test_budget():
    assert decode_budget(1) == 256
    assert decode_budget(20) == 256
    assert 256 < decode_budget(30) < 512
    assert decode_budget(60) == 512
    assert decode_budget(60, True) == 48


def test_eos_at_limit_not_truncated():
    calls, tail, meta = run([(256, 12)])
    assert calls == [256]
    assert tail.shape[1] == 256 and meta["eos"] and not meta["truncated"]


def test_retry_after_length_hit():
    calls, tail, meta = run([(256, None), (300, 11)])
    assert calls == [256, 512]
    assert tail.shape[1] == 300 and meta["eos"] and not meta["truncated"]
    assert len(meta["attempts"]) == 2 and meta["attempts"][0]["length_hit"]


def test_final_length_hit():
    calls, _, meta = run([(256, None), (512, None)])
    assert calls == [256, 512] and meta["truncated"]
    calls, _, meta = run([(512, None)], 60)
    assert calls == [512] and meta["truncated"]


def test_preview_no_retry():
    calls, _, meta = run([(48, None)], preview=True)
    assert calls == [48] and meta["truncated"]


def test_prompt_eos_is_not_generated_eos():
    calls, _, meta = run([(3, None)])
    assert calls == [256]
    assert not meta["eos"] and not meta["truncated"]
