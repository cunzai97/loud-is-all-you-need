# GPU LoRA Pilot & CER Benchmark (Experimental)

Optional, offline CUDA helper scripts reusing `../adapter_core.py` (FP32 master-weight
decoder `q_proj`/`v_proj` LoRA on top of a frozen FP16 local Qwen3-ASR checkpoint).

Nothing here modifies the original corpus database, base model weights, or running
dictation service. Keep all corpus files, generated adapters, and benchmark reports
**outside** this repository.

## 1. Optional silver pre-correction (read-only)

```bash
export OPENAI_API_KEY="your-local-or-proxy-key"
python3 experimental/trainer/gpu_pilot/prepare_silver.py \
  --db /path/to/personal-corpus/dataset.sqlite3 \
  --audio-dir /path/to/personal-corpus/audio \
  --out /path/to/private-exp/corpus_silver.jsonl \
  --proxy-url http://127.0.0.1:8791/v1/chat/completions \
  --model your-model-name
```

Treat LLM-corrected text strictly as silver pseudo-labels for pipeline smoke tests,
never as human-confirmed gold.

## 2. Train LoRA & run paired CER benchmark

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/.venv-asr-hf/bin/python -u \
  experimental/trainer/gpu_pilot/run_lora_benchmark.py \
  --base /path/to/local/Qwen3-ASR-1.7B-hf \
  --corpus /path/to/private-exp/corpus_silver.jsonl \
  --out-dir /path/to/private-exp/run1 \
  --label-field label \
  --epochs 2 \
  --lr 3e-5 \
  --accum 4
```

Outputs saved under `--out-dir`:
- `lora_best.safetensors`: best validation-loss FP32 LoRA adapter.
- `benchmark_summary.json`: aggregate CER, latency (`avg`/`p50`/`p95`), and win/tie/loss counts (no transcripts).

## Lessons from pilot runs

- Small corpora (~30 min / ~400 utterances) can lower validation loss while slightly
  regressing CER due to filler/phrasing drift and insufficient repetition of rare terms.
- Evaluating against mostly uncorrected `raw` ASR labels produces misleadingly low base
  CER; use a human-verified validation set before promoting any adapter.
- Unmerged LoRA branches add noticeable per-layer latency; merge weights into a copy of
  the base model before considering production deployment.
