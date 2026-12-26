"""Parameterized LLM silver pre-correction helper for local ASR corpus snapshots.

Reads a local corpus SQLite database in read-only mode (never modifies it) and
writes a separate JSONL file with conservative verbatim corrections for pilot
experiments. Do not treat silver labels as human-confirmed gold.
"""
import argparse
import json
import os
import sqlite3
import time
import urllib.request
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a verbatim ASR transcript proofreader for technical dictation.\n"
    "Fix only clear homophone typos, English technical term casing/spelling, "
    "and obvious segmentation errors.\n"
    "Do NOT delete fillers, rewrite sentences, reorder clauses, or add content "
    "that was not spoken. Keep uncertain text unchanged.\n"
    'Return ONLY valid JSON: {"items": [{"id": "...", "text": "..."}]} '
    "preserving the exact item count and order."
)


def call_llm(batch, proxy_url: str, model: str, api_key: str, timeout: int):
    payload = json.dumps(
        {"items": [{"id": r["id"], "text": r["raw"]} for r in batch]},
        ensure_ascii=False,
    )
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 4096,
            "stream": False,
            "thinking": {"type": "disabled"},
            "reasoning_effort": "none",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": payload},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(proxy_url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    parsed = json.loads(content)
    return {x["id"]: str(x["text"]).strip() for x in parsed["items"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path, help="Path to corpus dataset.sqlite3")
    parser.add_argument("--audio-dir", required=True, type=Path, help="Directory containing <id>.flac files")
    parser.add_argument("--out", required=True, type=Path, help="Output JSONL path (outside repo)")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:8791/v1/chat/completions")
    parser.add_argument("--model", required=True, help="OpenAI-compatible model name")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    conn = sqlite3.connect(f"file:{args.db.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, session_id, session_started_at, duration_ms, raw, split "
        "FROM samples ORDER BY created_at ASC"
    ).fetchall()
    conn.close()

    valid = []
    for r in rows:
        audio = args.audio_dir / f"{r['id']}.flac"
        raw = (r["raw"] or "").strip()
        if not audio.exists() or not raw or r["duration_ms"] < 200 or r["duration_ms"] > 59000:
            continue
        valid.append({
            "id": r["id"],
            "session_id": r["session_id"],
            "session_started_at": r["session_started_at"],
            "duration_ms": r["duration_ms"],
            "audio": str(audio.resolve()),
            "raw": raw,
            "split": r["split"],
        })

    print(
        f"Loaded {len(valid)} valid rows "
        f"(train={sum(x['split']=='train' for x in valid)}, "
        f"validation={sum(x['split']=='validation' for x in valid)})",
        flush=True,
    )

    corrected = {}
    failed = 0
    t0 = time.monotonic()
    for i in range(0, len(valid), args.batch_size):
        chunk = valid[i : i + args.batch_size]
        ok = False
        for attempt in range(2):
            try:
                corrected.update(call_llm(chunk, args.proxy_url, args.model, api_key, args.timeout))
                ok = True
                break
            except Exception as exc:
                print(f"  batch {i // args.batch_size + 1} attempt {attempt + 1} error: {exc}", flush=True)
                time.sleep(1.5)
        if not ok:
            failed += 1
        if (i // args.batch_size + 1) % 5 == 0 or i + args.batch_size >= len(valid):
            print(f"  progress: {min(i + args.batch_size, len(valid))}/{len(valid)} ({time.monotonic() - t0:.1f}s)", flush=True)

    changed = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in valid:
            text = corrected.get(r["id"], "").strip()
            if not text or len(text) < len(r["raw"]) * 0.5 or len(text) > len(r["raw"]) * 1.5 + 10:
                text = r["raw"]
            if text != r["raw"]:
                changed += 1
            r["label"] = text
            r["label_source"] = f"llm_silver:{args.model}"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Done in {time.monotonic() - t0:.1f}s | failed_batches={failed} | changed={changed}/{len(valid)} | out={args.out}")


if __name__ == "__main__":
    main()
