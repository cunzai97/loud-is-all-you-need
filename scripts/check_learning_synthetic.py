#!/usr/bin/env python3
"""Optional local end-to-end smoke test. Never passes user history to a model."""

import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dictation_learning import Learner


def free_gpu():
    for card in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            if (card / "vendor").read_text().strip() == "0x1002" and (
                card / "device"
            ).read_text().strip() == "0x744c":
                return (
                    int((card / "mem_info_vram_total").read_text())
                    - int((card / "mem_info_vram_used").read_text())
                ) / (1 << 30)
        except (OSError, ValueError):
            continue
    return 0


def active_asr():
    # Metadata only. Do not read the user's speech or the contents of any log.
    history = ROOT / "logs/dictation_history.jsonl"
    recent = history.exists() and time.time() - history.stat().st_mtime < 60
    workers = subprocess.run(
        ["pgrep", "-f", r"^[^ ]*python[^ ]* .*workers[.]asr_hf:app"],
        capture_output=True,
    )
    return recent or workers.returncode != 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--live",
        action="store_true",
        help="one inference, only against a verified idle local resident model",
    )
    a = p.parse_args()
    if a.live and (
        active_asr() or free_gpu() < 3.0 or shutil.disk_usage(ROOT).free < 5 * (1 << 30)
    ):
        print("未发送：听写近期在用，或可用显存/磁盘不足。")
        return 2
    words = [
        "芯片版图用 FlexRoute 做布线",
        "在芯片版图复查 FlexRoute",
        "GPU 推理启用 KVCache",
        "在 GPU 上测 KVCache",
        "网页前端使用 ReactDOM",
        "网页前端检查 ReactDOM",
    ]
    with tempfile.TemporaryDirectory(prefix="local-vocab-smoke-") as tmp:
        root = Path(tmp)
        path = root / "synthetic.jsonl"
        now = time.time()
        path.write_text(
            "\n".join(
                json.dumps(
                    {
                        "ts": dt.datetime.fromtimestamp(
                            now - i - 1, dt.timezone.utc
                        ).isoformat(),
                        "delivery": "sent",
                        "raw": s,
                        "final": s,
                    },
                    ensure_ascii=False,
                )
                for i, s in enumerate(words)
            ),
            encoding="utf8",
        )
        ranker = None if a.live else (lambda rows, _stop: rows[:3])
        idle = (
            (lambda: not active_asr() and free_gpu() >= 2.5) if a.live else lambda: True
        )
        learner = Learner(
            root / "private" / "state.json",
            path,
            SimpleNamespace(get=dict),
            idle,
            ranker,
        )
        start = time.monotonic()
        if not learner.launch(True):
            print("未发送：不空闲。")
            return 2
        lowest = free_gpu()
        while learner.guard.locked():
            if a.live:
                lowest = min(lowest, free_gpu())
                if lowest < 2.5 or active_asr() or time.monotonic() - start > 16:
                    learner.cancel()
            time.sleep(0.1)
        result = learner.store.snapshot()
        print("真实本机模型" if a.live else "模拟排序器", learner.status)
        print("合成建议：", [(r["term"], r["group"]) for r in result["pending"]])
        if a.live:
            print(
                "耗时（秒）",
                round(time.monotonic() - start, 2),
                "最低空闲显存（GiB）",
                round(lowest, 2),
            )
        return 0 if result["rows"] == len(words) else 1


if __name__ == "__main__":
    raise SystemExit(main())
