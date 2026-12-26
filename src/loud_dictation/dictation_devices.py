"""Passive hardware discovery and identity-bound worker placement; no torch import."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
MIN_FREE = {"rocm": 6144, "cuda": 5632}
PYVER = f"python{sys.version_info.major}.{sys.version_info.minor}"
ORDERS = ("rocm_first", "cuda_first", "most_free")
DEFAULT_POLICY = {
    "order": "rocm_first",
    "allow_rocm": True,
    "allow_cuda": True,
    "rocm_id": "",
    "cuda_id": "",
    "reserve_mib": 2048,
    "extra_mib": 1024,
    "min_free_mib": 0,
    "cpu_threads": 8,
    "asr_python": "",
    "rocm_venv": "",
    "allow_untested_rocm": False,
}


def policy(raw=None):
    raw = raw if isinstance(raw, dict) else {}
    out = dict(DEFAULT_POLICY)
    if raw.get("order") in ORDERS:
        out["order"] = raw["order"]
    for k in ("allow_rocm", "allow_cuda", "allow_untested_rocm"):
        if type(raw.get(k)) is bool:
            out[k] = raw[k]
    for k in ("rocm_id", "cuda_id", "asr_python", "rocm_venv"):
        if isinstance(raw.get(k), str):
            out[k] = raw[k].strip()
    for k, lo, hi in (
        ("reserve_mib", 2048, 65536),
        ("extra_mib", 512, 32768),
        ("min_free_mib", 0, 131072),
        ("cpu_threads", 1, 128),
    ):
        try:
            v = int(raw.get(k, out[k]))
            if lo <= v <= hi:
                out[k] = v
        except (ValueError, TypeError, OverflowError):
            pass
    return out


def pci(value):
    m = re.fullmatch(
        r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-7])", value.strip()
    )
    if not m:
        return ""
    return f"{int(m[1], 16):04x}:{m[2].lower()}:{m[3].lower()}.{m[4]}"


@dataclass(frozen=True)
class GPU:
    backend: str
    id: str
    pci: str
    name: str
    total_mib: int
    free_mib: int
    selector: str
    index: int | None = None
    arch: str = ""
    note: str = ""


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _props(path):
    try:
        return dict(
            line.split(None, 1) for line in path.read_text().splitlines() if " " in line
        )
    except OSError:
        return {}


def _amd(sysroot, runner):
    drm = sysroot / "class/drm"
    kfd = sysroot / "class/kfd/kfd/topology/nodes"
    nodes = []
    for p in kfd.glob("*/properties"):
        x = _props(p)
        try:
            if (
                int(x.get("simd_count", "0")) > 0
                and int(x.get("drm_render_minor", "0")) > 0
            ):
                nodes.append(x)
        except ValueError:
            pass
    out = []
    seen = set()
    for card in drm.glob("card[0-9]*"):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        try:
            if _read(dev / "vendor").lower() != "0x1002":
                continue
            bdf = pci(dev.resolve().name)
            if not bdf or bdf in seen:
                continue
            seen.add(bdf)
            total = int(_read(dev / "mem_info_vram_total")) // MIB
            used = int(_read(dev / "mem_info_vram_used")) // MIB
            if total <= 0 or used < 0:
                continue
        except (ValueError, OSError):
            continue
        matches = []
        for node in nodes:
            try:
                render = drm / f"renderD{int(node['drm_render_minor'])}" / "device"
                if render.exists() and render.resolve() == dev.resolve():
                    loc = int(node["location_id"])
                    domain = int(node.get("domain", "0"))
                    node_bdf = (
                        f"{domain:04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7}"
                    )
                    if node_bdf == bdf:
                        matches.append(node)
            except (KeyError, ValueError, OSError):
                pass
        selector = ""
        arch = ""
        note = "ROCr 物理映射不可核实，不能安全用于模型"
        uid = ""
        if len(matches) == 1:
            node = matches[0]
            try:
                target = int(node.get("gfx_target_version", "0"))
                if target:
                    arch = (
                        f"gfx{target // 10000}{(target // 100) % 100:x}{target % 100:x}"
                    )
                kernel = int(node.get("unique_id", "0"))
                sys_id = int(_read(dev / "unique_id") or "0", 16)
                if (
                    kernel
                    and sys_id == kernel
                    and len(
                        [
                            n
                            for n in nodes
                            if n.get("unique_id") == node.get("unique_id")
                        ]
                    )
                    == 1
                ):
                    uid = f"GPU-{kernel:016x}"
                    selector = uid
                    note = ""
                elif len(nodes) == 1 and not kernel and not sys_id:
                    selector = "0"
                    note = "唯一可核实的 ROCr 节点"
            except (ValueError, OSError):
                pass
        name = _read(dev / "product_name")
        if not name:
            try:
                name = (
                    runner(
                        ["lspci", "-s", bdf, "-nn"],
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=1,
                    )
                    .strip()
                    .split(": ", 1)[-1][:150]
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
        out.append(
            GPU(
                "rocm",
                uid or f"pci:{bdf}",
                bdf,
                name or f"AMD GPU {bdf}",
                total,
                max(0, total - used),
                selector,
                None,
                arch,
                note,
            )
        )
    return out


def _nvidia(runner):
    try:
        raw = runner(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    devices = []
    for cols in csv.reader(io.StringIO(raw), skipinitialspace=True):
        if len(cols) != 6:
            continue
        try:
            i = int(cols[0])
            uid = cols[1].strip()
            bdf = pci(cols[2])
            total = int(cols[4])
            free = int(cols[5])
            if (
                not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uid)
                or not bdf
                or total <= 0
                or not 0 <= free <= total
            ):
                continue
            devices.append(GPU("cuda", uid, bdf, cols[3].strip(), total, free, uid, i))
        except ValueError:
            continue
    return devices


def discover_devices(root=Path("/sys"), runner=None):
    runner = runner or subprocess.check_output
    return _amd(Path(root), runner) + _nvidia(runner)


def _pci_sort(gpu):
    domain, bus, df = gpu.pci.split(":")
    slot, function = df.split(".")
    return (int(domain, 16), int(bus, 16), int(slot, 16), int(function, 16))


def _mask_ok(gpu, inventory, key, environ):
    value = environ.get(key)
    if value is None:
        return True
    text = str(value).strip()
    if not text or text.lower() in ("none", "void", "-1"):
        return False
    if key == "NVIDIA_VISIBLE_DEVICES" and text.lower() == "all":
        return True
    tokens = [x.strip() for x in text.split(",")]
    if not tokens or any(not t for t in tokens):
        return False
    peers = [g for g in inventory if g.backend == gpu.backend]
    # Every token must resolve; CUDA may stop parsing after the first bad entry,
    # so accepting a later valid UUID could widen an originally restrictive mask.
    allowed = set()
    for token in tokens:
        if token.isdigit():
            index = int(token)
            if len(peers) == 1 and index == 0:
                selected = peers[0]
            elif (
                gpu.backend == "cuda"
                and key in ("CUDA_VISIBLE_DEVICES", "DICTATION_CUDA_VISIBLE_DEVICES")
                and environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
                and str(environ.get("NVIDIA_VISIBLE_DEVICES", "all")).lower() == "all"
                and all(g.pci for g in peers)
                and len({g.pci for g in peers}) == len(peers)
                and index < len(peers)
            ):
                # CUDA_DEVICE_ORDER=PCI_BUS_ID proves PCI ordering, NOT SMI index.
                selected = sorted(peers, key=_pci_sort)[index]
            else:
                return False
        else:
            candidates = [
                p
                for p in peers
                if p.selector.startswith("GPU-") and p.selector.lower() == token.lower()
            ]
            if len(candidates) != 1:
                return False
            selected = candidates[0]
        if not selected.selector:
            return False
        allowed.add(selected.id)
    return gpu.id in allowed


def visible(gpu, inventory, environ=None):
    environ = os.environ if environ is None else environ
    if not gpu.selector:
        return False
    masks = (
        (
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "DICTATION_CUDA_VISIBLE_DEVICES",
        )
        if gpu.backend == "cuda"
        else (
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
            "DICTATION_ROCR_VISIBLE_DEVICES",
        )
    )
    return all(_mask_ok(gpu, inventory, key, environ) for key in masks)


def eligible(preferred, raw, inventory, environ=None):
    cfg = policy(raw)
    items = [
        g
        for g in inventory
        if visible(g, inventory, environ)
        and cfg["allow_" + g.backend]
        and (preferred == "auto" or preferred == g.backend)
        and (not cfg[g.backend + "_id"] or cfg[g.backend + "_id"] in (g.id, g.pci))
    ]
    items = [
        g
        for g in items
        if g.backend != "rocm" or (g.arch == "gfx1100" or cfg["allow_untested_rocm"])
    ]
    if cfg["order"] == "most_free":
        return sorted(items, key=lambda g: (-g.free_mib, g.id))
    first = "cuda" if cfg["order"] == "cuda_first" else "rocm"
    return sorted(items, key=lambda g: (g.backend != first, -g.free_mib, g.id))


def resolve_python(config=None):
    cfg = policy(config)
    return Path(
        os.getenv("SLASH_ASR_PYTHON")
        or os.getenv("DICTATION_ASR_PYTHON")
        or cfg["asr_python"]
        or ROOT / ".venv-asr-hf/bin/python"
    ).expanduser()


def rocm_site(config=None, pyver=None):
    cfg = policy(config)
    pyver = pyver or PYVER
    venv = Path(
        os.getenv("SLASH_ROCM_VENV")
        or os.getenv("DICTATION_ROCM_VENV")
        or cfg["rocm_venv"]
        or ROOT / ".venv-asr-rocm"
    ).expanduser()
    site = venv / "lib" / pyver / "site-packages"
    return site if (site / "torch/lib/libtorch_hip.so").is_file() else None


def free_mib():
    # Backward-compatible aggregate only; live placement never consumes it.
    inv = discover_devices()
    return {
        d: max(
            (g.free_mib for g in inv if g.backend == d and visible(g, inv)), default=0
        )
        for d in ("rocm", "cuda")
    }


def candidates(preferred, free, resident=None):
    # Backward-compatible helper for callers/tests; ASRClient now uses eligible().
    if preferred == "auto":
        return [
            d
            for d in ("rocm", "cuda")
            if (d != "rocm" or rocm_site())
            and (d == resident or free.get(d, 0) >= MIN_FREE[d])
        ] + ["cpu"]
    return ["cpu"] if preferred == "cpu" else [preferred, "cpu"]


def available_ram_mib():
    try:
        avail = (
            int(
                next(
                    line.split()[1]
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")
                )
            )
            // 1024
        )
    except (OSError, ValueError, StopIteration):
        return 0
    try:
        rel = next(
            line.split(":", 2)[2]
            for line in Path("/proc/self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        ).lstrip("/")
        control = Path("/sys/fs/cgroup") / rel
        for folder in (control, *control.parents):
            if not folder.is_relative_to(Path("/sys/fs/cgroup")):
                break
            maximum = _read(folder / "memory.max")
            current = _read(folder / "memory.current")
            if maximum.isdigit() and current.isdigit():
                avail = min(avail, max(0, (int(maximum) - int(current)) // MIB))
    except (OSError, ValueError, StopIteration):
        pass
    return avail


def worker_environment(
    device,
    model,
    port,
    instance,
    gpu=None,
    config=None,
    python=None,
    corpus_root=None,
    corpus_mount=None,
):
    cfg = policy(config)
    env = dict(os.environ)
    threads = env.get("DICTATION_CPU_THREADS") or str(cfg["cpu_threads"])
    if not threads.isdigit() or not 1 <= int(threads) <= 128:
        raise RuntimeError("CPU线程数无效")
    env.update(
        ASR_MODEL=str(model),
        ASR_SERVICE_PORT=str(port),
        DICTATION_INSTANCE=instance,
        DICTATION_PARENT=str(os.getpid()),
        DICTATION_BACKEND=device,
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        OPENBLAS_NUM_THREADS=threads,
    )
    if corpus_root is not None:
        env["DICTATION_CORPUS_ROOT"] = str(corpus_root)
    if corpus_mount is not None:
        env["DICTATION_CORPUS_MOUNT"] = str(corpus_mount)
    for key in (
        "CUDA_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "GPU_DEVICE_ORDINAL",
        "PYTHONPATH",
        "DICTATION_GPU_ID",
        "DICTATION_GPU_PCI",
        "DICTATION_GPU_ARCH",
        "DICTATION_ALLOW_UNTESTED_ROCM",
    ):
        env.pop(key, None)
    if device == "cpu":
        env.update(
            CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES=""
        )
        return env
    if not gpu or gpu.backend != device or not gpu.selector:
        raise RuntimeError("未核实目标物理GPU，拒绝启动")
    env.update(
        DICTATION_GPU_ID=gpu.id,
        DICTATION_GPU_PCI=gpu.pci,
        DICTATION_GPU_ARCH=gpu.arch,
        DICTATION_ALLOW_UNTESTED_ROCM="1" if cfg["allow_untested_rocm"] else "0",
    )
    if device == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = gpu.selector
    elif device == "rocm":
        python = Path(python or resolve_python(cfg))
        try:
            ver = subprocess.check_output(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import sys;print(f'python{sys.version_info.major}.{sys.version_info.minor}')",
                ],
                text=True,
                timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError("无法核实ASR Python版本")
        site = rocm_site(cfg, ver)
        asr = python.parent.parent / "lib" / ver / "site-packages"
        if not site or not asr.is_dir():
            raise RuntimeError("ASR及ROCm Python环境不匹配")
        env.update(
            PYTHONPATH=os.pathsep.join([str(asr), str(site)]),
            ROCR_VISIBLE_DEVICES=gpu.selector,
        )
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(site / "_rocm_sdk_core/lib"), env.get("LD_LIBRARY_PATH")])
        )
    else:
        raise RuntimeError("不支持的ASR设备")
    return env


def _uuid_hex(value):
    if isinstance(value, bytes) and len(value) in (8, 16):
        return value.hex()
    if value is None:
        return ""
    s = str(value).strip()
    if s.lower().startswith("gpu-"):
        s = s[4:]
    compact = s.replace("-", "").lower()
    return compact if re.fullmatch(r"[0-9a-f]{16}|[0-9a-f]{32}", compact) else ""


def attest_properties(identity, expected_pci, props):
    """Compare independent runtime metadata where exposed; do not invent attestation.

    The worker separately verifies exact configured selector and one visible card.
    Some torch builds expose neither UUID nor BDF. Those retain selector-bound
    status, not an independent physical attestation.
    """
    expected = _uuid_hex(identity)
    value = getattr(props, "uuid", None)
    actual = _uuid_hex(value)
    physical = getattr(props, "pci_bus_id", None)
    actual_pci = pci(physical) if isinstance(physical, str) else ""
    expected_pci = pci(expected_pci)
    if expected and actual and expected != actual:
        raise RuntimeError("GPU 驱动报告的 UUID 与所选物理卡不符")
    if expected_pci and actual_pci and expected_pci != actual_pci:
        raise RuntimeError("GPU 驱动报告的 PCI BDF 与所选物理卡不符")
    return {
        "attested": bool(
            (expected and actual and expected == actual)
            or (expected_pci and actual_pci and expected_pci == actual_pci)
        ),
        "actual_uuid": actual,
        "actual_pci": actual_pci,
    }
