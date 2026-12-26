"""Opt-in local adapter deployment hook. Missing permit = original model.
No training or configuration mutation, no network, no hot switch.
"""
from pathlib import Path
import os
import json
import stat
import sys
import platform

from app.config_store import app_data_dir
_CORPUS_OVERRIDE=os.getenv("DICTATION_CORPUS_ROOT")
TRAINER=(Path(_CORPUS_OVERRIDE).expanduser() if _CORPUS_OVERRIDE else app_data_dir()/"personal-asr-training")/"trainer"


def _private(path, directory=False):
    s = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(s.st_mode) or s.st_uid != os.getuid() or (
        stat.S_IMODE(s.st_mode) != (0o700 if directory else 0o600)
    ) or (not directory and s.st_nlink != 1):
        raise ValueError("personal ASR permissions invalid")


def apply(model, model_path, device):
    # Normal path: no import from the learner/trainer, no model hash or GPU query.
    if _CORPUS_OVERRIDE=="":return {"version":"base","state":"default"}
    permit = TRAINER / "deployment.json"
    if not permit.exists() and not permit.is_symlink():
        return {"version": "base", "state": "default"}
    try:
        expected_mount=os.getenv("DICTATION_CORPUS_MOUNT","")
        if not TRAINER.is_absolute() or any(p.is_symlink() for p in (TRAINER,*TRAINER.parents)):
            raise ValueError("unsafe training directory")
        if expected_mount and (not os.path.ismount(expected_mount) or TRAINER.stat().st_dev!=Path(expected_mount).stat().st_dev):
            raise ValueError("configured training volume not mounted")
        _private(TRAINER.parent, True)
        _private(TRAINER, True)
        _private(permit)
        explicit = json.loads(permit.read_text())
        if explicit.get("schema") == 1 and explicit.get("version") == "base":
            return {"version": "base", "state": "manual_base"}
        # Only our own owner-private fixed-path modules. Add the known trainer
        # temporarily, never accept an import path from a report or client.
        for name in ("deployment.py", "adapter_core.py", "corpus.py", "run.py", "scoring.py"):
            _private(TRAINER / name)
        p = str(TRAINER)
        sys.path.insert(0, p)
        try:
            import deployment as release
            from adapter_core import install
            import torch
            import transformers
            if device == "cuda" and torch.cuda.mem_get_info()[0] < 2.5 * 2**30:
                raise ValueError("adapter VRAM safety guard")
            device_id = "rocm" if device == "cuda" and torch.version.hip else device
            name = torch.cuda.get_device_name(0) if device != "cpu" else platform.processor()
            allowed = release.permitted(model_path, device_id, name, torch.__version__, transformers.__version__)
            if not allowed:
                return {"version": "base", "state": "manual_base"}
            version, file = allowed
            install(model, file)
            return {"version": version, "state": "active"}
        finally:
            sys.path.remove(p)
    except Exception as exc:
        # install() rolls back any partial layer replacement. Any validation
        # failure before install() leaves base untouched. Keep live ASR usable.
        return {"version": "base", "state": "fallback", "reason": type(exc).__name__}
