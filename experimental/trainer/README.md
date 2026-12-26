# Slash experimental local ASR adaptation

**Optional developer tool, not part of the normal dictation flow.** Slash can collect and audit a local speech corpus without this module. Nothing here records from the microphone, labels data automatically, starts a server, phones home, downloads weights, installs packages, updates the dictation worker or changes application settings. The base remains untouched. A manually published adapter can only be used by the separate, opt-in `trial` command. This is not a production GPU/real-time integration promise.

## Supported scope

- Linux/POSIX, Python 3.12 tested. Local, materialized native Hugging Face Qwen3-ASR safetensors checkpoint (requesting remote code is disabled); CPU FP32, SDPA, four threads, experimental decoder-only LoRA. No CUDA/ROCm support in this public candidate.
- Reuse a working Qwen3-ASR Python environment. Required packages: compatible PyTorch, Transformers with native Qwen3-ASR support, NumPy, soundfile/libsndfile, safetensors, accelerate. Native Transformers 5.13.0 and PyTorch 2.6 were used for the CPU-only portability checks. Other combinations and model sizes are not qualified. The tools do not attempt to fetch missing dependencies or models.
- No model parameters, model card credentials, voice recordings, corpus database, terms, reference text, fingerprints, trained adapters or diagnostic dumps belong in this source repository. You choose and obtain your own licensed base checkpoint. Review the checkpoint's own license, upstream dependency licenses and consent for any voice data before distribution or use. The included code does not redistribute or relicense their weights or recordings.
- Reference training input convention: [Qwen3-ASR finetuning README](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md). The implementation uses the native HF architecture, rather than copying the upstream older wrapper; compare [upstream masking and accumulation discussion](https://github.com/QwenLM/Qwen3-ASR/issues/216).

## Human-verified local corpus

Use the application's opt-in local recorder and review controls. A transcript is a **verbatim, human-reviewed record of the sound**, not a polished idea of what the speaker might have meant. A machine transcript, a correction model's suggested text, or an unchanged sent message is never accepted as training gold without explicit review. Include routine correct speech as well as representative errors; exclude clipped, uncertain, overlapping, unauthorized or private-in-context segments.

The trainer consumes a managed, immutable v1 export directory from the Slash recorder. The audio/text JSONL, provenance manifest and actual decoded PCM must agree. It verifies source, timestamps, human-confirmed gold revisions, actual audio SHA-256, file SHA-256, and JSONL SHA-256. It cross-checks only approved gold and revision metadata against the recorder's local SQLite database in read-only mode on each execution; no raw/candidate fields are read as labels. A revoked, deleted or amended label blocks stale snapshots from being reused. Unpublishing an adapter does not erase knowledge already learned by a saved weight; retire affected copied adapters and start a new experiment without revoked data.

This first version targets the recorder's Chinese-prefixed corpus. English is an explicit format option for a compatible human-reviewed English corpus using the exact same schema, not a claim that the current recorder can produce an English corpus or that English adaptation has been benchmarked.

You must create your own independent human-confirmed **fixed reference** JSONL in a separate owner-private directory *outside the recorder and the training output*. No example recordings or personal reference labels are bundled. Rows have this format, with all values illustrative placeholders:

```json
{"id":"reference-001","session_id":"session-a","session_start_unix":1700000000,"audio":"/absolute/path/to/reference/clip001.wav","text":"language Chinese<asr_text>replace with the actual verified spoken transcript","human_confirmed":true}
```

Use at least 20 reviewed clips from at least three independent half-hour blocks; 16kHz mono PCM16 WAV/FLAC, 0.1–60 seconds. Use distinct session IDs and actual Unix timestamps; never make up these fields to reach a threshold. Preserve that reference set unchanged. If your benchmark or critical vocabulary changes, start a new separate experiment. The trainer pins supplied local hashes at initialization and rejects any later changes or overlap with training.

An optional `--terms` path may be a private JSON array of your own important terms, e.g. `["project codename", "component label"]`. Terms are evaluation markers, not training targets or automatically learned vocabulary.

## Run locally

Paths below are placeholders you must choose. Store private recordings, manifests, terms, reports, and every output outside your source checkout. Owner-only 0700 directories, 0600 regular files, no symlinks. Keep enough disk space and secure your own system. This tool checks at least 5 GiB root free, a configurable 5+ GiB output-disk reserve, and a persistent output mount if requested.

```bash
cd path/to/experimental/trainer
# Use your own already-installed environment. Do not point at a remote model ID.
export PYTHON=python3
export OUTPUT="/absolute/private/experiments/first"
export DATASET="/absolute/private/slash-corpus"
export BASE="/absolute/models/local-qwen3-asr"
export FIXED="/absolute/private/benchmark/reference.jsonl"
export SNAPSHOT="$DATASET/exports/your-reviewed-export-id"
umask 077
mkdir -p "$OUTPUT"
export TMPDIR="$OUTPUT" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
"$PYTHON" -B trainer.py init --base "$BASE" --dataset "$DATASET" --holdout "$FIXED" --registry "$OUTPUT"
# Review plan. Optional --terms and --mount are local paths; for a dedicated disk,
# e.g. use --min-free-gib 35. Only the explicit second command creates project.json.
"$PYTHON" -B trainer.py init --base "$BASE" --dataset "$DATASET" --holdout "$FIXED" --registry "$OUTPUT" --execute
"$PYTHON" -B trainer.py train --registry "$OUTPUT" --snapshot "$SNAPSHOT"
# Execute only when the readiness check passes:
"$PYTHON" -B trainer.py train --registry "$OUTPUT" --snapshot "$SNAPSHOT" --execute
```

Initialization and training can require a long checksum pass over the local checkpoint. Training may take substantial CPU time and memory. It requires at least 32 GiB available host RAM. Do not run concurrently with memory-heavy interactive jobs. The initial threshold is a conservative **pilot planning heuristic**, not a proof against overfitting: at least 30 minutes / 120 approved training samples from six or more half-hour blocks across two or more days, plus 25 development samples from three independent blocks. Recording 30 minutes in total is not sufficient if exclusions or held-out clips reduce usable gold. A larger and more varied corpus can help, but does not guarantee improvement.

All original audio encoder, multimodal projector, language and output weights are frozen. Decoder attention q/v LoRA uses rank 4, alpha 8, AdamW learning rate 2e-5, FP32, one-example microbatches, four-sample token-weighted accumulation, gradient clipping and a maximum of two epochs. Only assistant transcript and real terminal token receive supervision, even if pad and EOS IDs coincide. Audio placeholders, prompt and padding are masked. Development loss above the best-so-far ends training; a candidate is saved only if its held-out development loss improves over the base. Each new candidate starts from the pinned base, with representative old approved examples retained alongside new ones; don't repeatedly train and erase entire historical batches.

After a candidate freezes, collect and independently review **new later sessions**, then export again. The recorder's session/time-block validation partition is deterministically subdivided into development and test; no row from the shared session block appears across splits. The prospective test excludes previously seen audio, normalized text, session IDs and time-block IDs. A testing set must meet at least 80 samples from eight time blocks over at least three days after candidate creation. Coverage also includes at least 10 numeric and 10 negation examples. Optional user terms impose additional coverage. These are conservative local release criteria, not universal statistical thresholds. The fixed reference set is a regression sentinel and is never used for training, development ranking or deciding what examples to record next.

```bash
export VERSION="candidate-id-printed-by-training"
export FRESH="$DATASET/exports/later-reviewed-export-id"
"$PYTHON" -B trainer.py evaluate --registry "$OUTPUT" --version "$VERSION" --snapshot "$FRESH"
"$PYTHON" -B trainer.py evaluate --registry "$OUTPUT" --version "$VERSION" --snapshot "$FRESH" --execute
# Only actual PASS evidence from the previous command can be selected.
export REPORT="$OUTPUT/versions/$VERSION/eval-actual-report-id.json"
"$PYTHON" -B trainer.py select --registry "$OUTPUT" --version "$VERSION" --report "$REPORT" --execute
"$PYTHON" -B trainer.py publish --registry "$OUTPUT" --execute
# Publication is a local trial permit: it does NOT change Slash's worker.
"$PYTHON" -B trainer.py trial --registry "$OUTPUT" --audio /absolute/path/to/a-new-local-clip.wav --execute
"$PYTHON" -B trainer.py unpublish --registry "$OUTPUT" --execute
"$PYTHON" -B trainer.py rollback --registry "$OUTPUT" --execute
```

All mutation commands default to plan-only without `--execute`. Some planning commands create an empty lock file. Qualified versions and evaluation reports are immutable artifacts by workflow; each includes a code/base/adapter/source snapshot checksum, software/config and paired per-utterance counts but no generated hypotheses. The trial loader checks current selection, report and compatible CPU software. Publishing writes only a private pointer; rollback safely invalidates an older release and restores the previous selection. Base can always be restored by unpublishing. No production activation, service reload, GPU use or network access is part of these commands.

### Gate

Candidate vs original and previously selected version: prospective overall mixed-character error rate (CER) must improve by at least 0.5 percentage points or 10% relative; a paired half-hour-group bootstrap interval's upper endpoint for CER difference must be negative. Newly introduced critical-term, numeric or negation errors cannot be offset by other examples. Prospective tail errors may not increase; small noncritical variation on the permanent reference set is tolerated. If a user-defined terms list exists, vocabulary-containing and ordinary groups are assessed separately. P95 in-process serial decoding time may increase at most 10%, under the same runtime. This is a *sampled*, conservative release heuristic and not a general-population guarantee. Numeric writing variants may need adjudication, as scoring intentionally avoids a correction model. Queueing, microphone and live UI latency are not tested by this gate.

## Verification (no actual recordings required)

```bash
"$PYTHON" -B verify.py
# Optional, after obtaining your own compatible offline base:
"$PYTHON" -B smoke.py --base "$BASE" --scratch "$OUTPUT" --execute
```

`verify.py` uses synthetic temporary WAV/FLAC, a minimal SQLite export schema, simulated score fixtures, and a tiny adapter math check. Fixture directories are made adjacent to the source tree and removed automatically: run with that parent writable and never use a live corpus as a fixture. Fake reports are strictly test fixtures, not quality evidence. `smoke.py` uses a generated tone and your local original model, checks one gradient update, save/restore and original logits after removal, then deletes the temporary adapter. No user gold and no production publication. Neither proves useful personalization. No actual GPU or full real-corpus training/desktop deployment is qualified by these tests.

**Experimental optional module.** Normal Slash can ship corpus capture, review, and export without including this trainer. A future production adapter integration must independently qualify the actual target hardware and live ASR pipeline. Never load a CPU-validated artifact automatically on a user's GPU.
