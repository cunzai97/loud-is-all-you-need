"""CUDA FP16 decoder-only LoRA pilot trainer & paired CER benchmark for Qwen3-ASR.

Reuses experimental/trainer/adapter_core.py (FP32 master weights on q_proj/v_proj).
Runs completely offline; never modifies base weights or production services.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
)

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapter_core

TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+", re.IGNORECASE)


def tok_cer(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def edit_dist(a: list[str], b: list[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ai == b[j - 1] else 1))
        prev = curr
    return prev[m]


def load_audio(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sr} Hz for {path}")
    return x


def make_inputs(proc, x: np.ndarray, language: str, device, dtype):
    msg = [[
        {"role": "system", "content": [{"type": "text", "text": language}]},
        {"role": "user", "content": [{"type": "audio", "audio": x}]},
    ]]
    out = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True)
    return {
        k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device=device))
        for k, v in out.items()
    }


def make_train_batch(proc, x: np.ndarray, target_text: str, language: str, device, dtype):
    full_text = f"language {language}<asr_text>{target_text}"
    inp = make_inputs(proc, x, language, device, dtype)
    tok = proc.tokenizer
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    targets = tok.encode(full_text, add_special_tokens=False) + [eos_id]
    if len(targets) > 512:
        return None, 0
    prefix_ids = inp["input_ids"]
    mask = inp["attention_mask"]
    kept = prefix_ids[0, mask[0].bool()]
    t = torch.tensor(targets, device=device, dtype=torch.long)
    ids = torch.cat([kept, t])[None]
    labs = torch.cat([torch.full_like(kept, -100), t])[None]
    inp["input_ids"] = ids
    inp["attention_mask"] = torch.ones_like(ids)
    inp["labels"] = labs
    return inp, len(targets)


@torch.inference_mode()
def recognize(model, proc, x: np.ndarray, language: str):
    t0 = time.perf_counter()
    inp = make_inputs(proc, x, language, model.device, model.dtype)
    prefix = inp["input_ids"].shape[1]
    budget = min(384, max(96, math.ceil(len(x) / 16000 * 14 / 32) * 32))
    seq = model.generate(**inp, max_new_tokens=budget, do_sample=False)[:, prefix:]
    hyp = proc.decode(seq, return_format="transcription_only")[0] or ""
    return str(hyp).strip(), (time.perf_counter() - t0) * 1000.0


@torch.inference_mode()
def eval_split(model, proc, rows, label_field: str, language: str, tag: str):
    edits = ref_len = 0
    lats = []
    per_item = []
    for i, r in enumerate(rows):
        x = load_audio(r["audio"])
        hyp, ms = recognize(model, proc, x, language)
        rt = tok_cer(r[label_field])
        ht = tok_cer(hyp)
        ed = edit_dist(rt, ht)
        edits += ed
        ref_len += len(rt)
        lats.append(ms)
        per_item.append({"edits": ed, "ref_len": len(rt)})
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"  [{tag}] {i + 1}/{len(rows)} CER={edits * 100 / max(1, ref_len):.2f}%", flush=True)
    cer = edits * 100.0 / max(1, ref_len)
    ls = sorted(lats)
    p50 = ls[len(ls) // 2]
    p95 = ls[min(len(ls) - 1, int(len(ls) * 0.95))]
    print(f"[{tag}] CER={cer:.2f}% ({edits}/{ref_len}) | avg={sum(lats)/len(lats):.0f}ms p50={p50:.0f}ms p95={p95:.0f}ms", flush=True)
    return {
        "cer": round(cer, 3),
        "edits": edits,
        "ref_tokens": ref_len,
        "avg_ms": round(sum(lats) / len(lats), 1),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "_per_item": per_item,
    }


@torch.inference_mode()
def val_loss(model, proc, rows, label_field: str, language: str):
    tot = cnt = 0.0
    for r in rows:
        b, k = make_train_batch(proc, load_audio(r["audio"]), r[label_field], language, model.device, model.dtype)
        if b is None:
            continue
        loss = model(**b, use_cache=False).loss.item()
        if math.isfinite(loss):
            tot += loss * k
            cnt += k
    return tot / max(1.0, cnt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Local Qwen3-ASR safetensors directory")
    parser.add_argument("--corpus", required=True, type=Path, help="Input JSONL with train/validation splits")
    parser.add_argument("--out-dir", required=True, type=Path, help="Private output directory (outside repo)")
    parser.add_argument("--label-field", default="label", help="JSONL field holding target transcript")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample-corrected", action="store_true",
                        help="Add one extra copy of rows where label != raw each epoch")
    parser.add_argument("--compare-adapter", type=Path, default=None,
                        help="Optional existing adapter .safetensors to evaluate on the same validation set")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = args.out_dir / "lora_best.safetensors"
    report_path = args.out_dir / "benchmark_summary.json"

    rows = [json.loads(l) for l in args.corpus.read_text("utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r["split"] == "train" and str(r.get(args.label_field, "")).strip()]
    val_rows = [r for r in rows if r["split"] == "validation" and str(r.get(args.label_field, "")).strip()]
    if not train_rows or not val_rows:
        raise SystemExit("Both train and validation splits must be non-empty.")

    print(f"Loaded corpus: train={len(train_rows)}, validation={len(val_rows)}", flush=True)
    proc = AutoProcessor.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    if not hasattr(proc.feature_extractor, "n_window"):
        proc.feature_extractor = Qwen3ASRFeatureExtractor.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.base, local_files_only=True, trust_remote_code=False,
        dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa",
    ).eval()

    base_res = eval_split(model, proc, val_rows, args.label_field, args.language, "BASE")

    compare_res = None
    if args.compare_adapter is not None:
        adapter_core.inject(model)
        adapter_core.restore(model, args.compare_adapter)
        model.eval()
        compare_res = eval_split(model, proc, val_rows, args.label_field, args.language, "COMPARE-LORA")
        adapter_core.detach(model)

    names = adapter_core.inject(model)
    trainable = list(adapter_core.params(model).values())
    print(f"Injected LoRA on {len(names)} modules ({sum(p.numel() for p in trainable):,} FP32 params)", flush=True)

    base_vl = val_loss(model, proc, val_rows, args.label_field, args.language)
    best_vl = base_vl
    adapter_core.save(model, adapter_path)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(args.seed)
    history = []
    t0 = time.monotonic()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_rows = list(train_rows)
        if args.oversample_corrected:
            ep_rows.extend(r for r in train_rows if r.get(args.label_field) != r.get("raw"))
        order = rng.permutation(len(ep_rows))
        ep_loss = ep_toks = 0.0
        for st in range(0, len(order), args.accum):
            idxs = order[st : st + args.accum]
            batches = []
            for idx in idxs:
                r = ep_rows[int(idx)]
                b, k = make_train_batch(proc, load_audio(r["audio"]), r[args.label_field], args.language, model.device, model.dtype)
                if b is not None:
                    batches.append((b, k))
            if not batches:
                continue
            w = sum(k for _, k in batches)
            optimizer.zero_grad(set_to_none=True)
            wl = 0.0
            for b, k in batches:
                out = model(**b, use_cache=False)
                loss = out.loss
                if torch.isfinite(loss.detach()):
                    wl += loss.detach().item() * k
                    scaler.scale(loss * (k / w)).backward()
                del out, loss
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            ep_loss += wl
            ep_toks += w
        model.eval()
        vl = val_loss(model, proc, val_rows, args.label_field, args.language)
        improved = vl < best_vl
        if improved:
            best_vl = vl
            adapter_core.save(model, adapter_path)
        history.append({"epoch": ep, "train_loss": round(ep_loss / max(1, ep_toks), 4), "val_loss": round(vl, 4), "saved": improved})
        print(f"[EPOCH {ep}] train_loss={ep_loss/max(1,ep_toks):.4f} val_loss={vl:.4f} best={best_vl:.4f} saved={improved}", flush=True)

    adapter_core.restore(model, adapter_path)
    model.eval()
    lora_res = eval_split(model, proc, val_rows, args.label_field, args.language, "LORA")

    wins = ties = losses = 0
    for b_it, l_it in zip(base_res["_per_item"], lora_res["_per_item"]):
        if l_it["edits"] < b_it["edits"]:
            wins += 1
        elif l_it["edits"] > b_it["edits"]:
            losses += 1
        else:
            ties += 1

    # Aggregate metrics only; no personal transcripts written to the summary report.
    report = {
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "base_val_loss": round(base_vl, 4),
        "best_val_loss": round(best_vl, 4),
        "history": history,
        "base": {k: v for k, v in base_res.items() if k != "_per_item"},
        "compare_lora": ({k: v for k, v in compare_res.items() if k != "_per_item"} if compare_res else None),
        "lora": {k: v for k, v in lora_res.items() if k != "_per_item"},
        "vs_base": {"wins": wins, "ties": ties, "losses": losses, "cer_delta_pp": round(lora_res["cer"] - base_res["cer"], 2)},
        "total_time_s": round(time.monotonic() - t0, 1),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
