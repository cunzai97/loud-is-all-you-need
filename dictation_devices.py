"""Desktop ASR placement. No torch import or GPU initialization in GTK."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MIB = 1024**2
MIN_FREE = {"rocm": 6144, "cuda": 5632}
PYVER = f"python{sys.version_info.major}.{sys.version_info.minor}"


def rocm_site():
    default = Path.home() / "work/ComfyUI-ROCm714/.venv-rocm10.1"
    for venv in [Path(os.getenv("DICTATION_ROCM_VENV") or ROOT / ".venv-asr-rocm"), default]:
        site = venv.expanduser() / "lib" / PYVER / "site-packages"
        if (site / "torch/lib/libtorch_hip.so").is_file():
            return site
    return None


def free_mib():
    free = {"rocm": 0, "cuda": 0}
    for path in Path("/sys/class/drm").glob("card[0-9]*/device"):
        try:
            if (path / "vendor").read_text().strip() != "0x1002":
                continue
            if (path / "device").read_text().strip() != "0x744c":
                continue
            total = int((path / "mem_info_vram_total").read_text())
            if total < 23 * 1024 * MIB:
                continue
            used = int((path / "mem_info_vram_used").read_text())
            free["rocm"] = max(0, (total - used) // MIB)
            break
        except (OSError, ValueError):
            continue
    try:
        info = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                os.getenv("DICTATION_CUDA_VISIBLE_DEVICES", "0"),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=1.5,
        )
        free["cuda"] = int(info.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return free


def candidates(preferred, free, resident=None):
    if preferred == "auto":
        return [
            d
            for d in ("rocm", "cuda")
            if (d != "rocm" or rocm_site()) and (d == resident or free[d] >= MIN_FREE[d])
        ] + ["cpu"]
    return ["cpu"] if preferred == "cpu" else [preferred, "cpu"]


def worker_environment(device, model, port, instance):
    env = dict(os.environ)
    env.update(
        ASR_MODEL=str(model),
        ASR_SERVICE_PORT=str(port),
        DICTATION_INSTANCE=instance,
        DICTATION_PARENT=str(os.getpid()),
        DICTATION_BACKEND=device,
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS=env.get("DICTATION_CPU_THREADS", "8"),
        MKL_NUM_THREADS=env.get("DICTATION_CPU_THREADS", "8"),
    )
    for key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "PYTHONPATH"):
        env.pop(key, None)
    if device == "rocm":
        site = rocm_site()
        if not site:
            raise RuntimeError("未找到 ROCm 版 PyTorch")
        # Prefer ASR's pinned transformers. Only this child sees the ROCm packages.
        asr = ROOT / ".venv-asr-hf/lib" / PYVER / "site-packages"
        env["PYTHONPATH"] = os.pathsep.join([str(asr), str(site)])
        env["ROCR_VISIBLE_DEVICES"] = env.get("DICTATION_ROCR_VISIBLE_DEVICES", "0")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(site / "_rocm_sdk_core/lib"), env.get("LD_LIBRARY_PATH")])
        )
    else:
        env["CUDA_VISIBLE_DEVICES"] = (
            env.get("DICTATION_CUDA_VISIBLE_DEVICES", "0") if device == "cuda" else ""
        )
    return env
