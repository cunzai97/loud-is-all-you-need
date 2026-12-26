"""Offline diagnostics. No torch import, microphone, HTTP, model load or writes."""
from __future__ import annotations
import argparse, ctypes.util, importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src" / "loud_dictation"))
sys.path.insert(0,str(ROOT))
from slash_paths import DEFAULT_MODEL
from dictation_polish import preferences_path
from dictation_model_config import local_asr_directory
from dictation_devices import resolve_python, policy, rocm_site

def read_prefs():
    path=preferences_path()
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size>1024**2:
            return {}
        raw=json.loads(path.read_text("utf-8"))
        return raw if isinstance(raw,dict) else {}
    except (OSError,ValueError,UnicodeError):
        return {}

def inspect(path=None, *, check_session=True):
    checks=[]
    prefs=read_prefs()
    rec=prefs.get("recording") if isinstance(prefs.get("recording"),dict) else {}
    policy_cfg=policy(prefs.get("device_policy"))
    def add(name, good, remedy):
        checks.append({"check":name,"ready":bool(good),"action":"" if good else remedy})
    for key in ("parec","paplay","xprop"):
        add(key,shutil.which(key),"安装 PulseAudio 工具和 X11 xprop（见 docs/INSTALL.md）")
    for key in ("X11","Xtst"):
        add("lib"+key,ctypes.util.find_library(key),"安装 X11 / XTest 运行时库")
    for key in ("gi","cairo","numpy","webrtcvad","soundfile"):
        add("GUI:"+key,importlib.util.find_spec(key),"用界面 Python 运行并安装 requirements-gui.txt")
    if check_session:
        add("X11 会话",os.getenv("XDG_SESSION_TYPE","x11")=="x11" and os.getenv("DISPLAY"),"登录 Linux X11 桌面，不使用 Wayland/无显示设备")
    p=resolve_python(policy_cfg)
    ok=p.is_file() and os.access(p,os.X_OK)
    add("ASR Python",ok,"安装独立 ASR 环境或选择解释器")
    if ok:
        try:
            s=subprocess.run([str(p),"-P","-B","-c","import importlib.util as u;print(int(all(u.find_spec(k) for k in ('torch','transformers','accelerate','uvicorn','fastapi','librosa'))))"],capture_output=True,text=True,timeout=6)
            add("ASR 依赖",s.returncode==0 and s.stdout.strip()=="1","安装 requirements-asr.txt 和匹配设备的 PyTorch")
        except (OSError,subprocess.SubprocessError):
            add("ASR 依赖",False,"检查 ASR Python 是否能运行")
    selected=path or os.getenv("ASR_MODEL") or rec.get("asr_model_path") or DEFAULT_MODEL
    try:
        local_asr_directory(Path(selected).expanduser(),details=True)
        ok=True
    except (OSError,ValueError,TypeError,KeyError):
        ok=False
    add("本地 Qwen3-ASR 权重和架构",ok,"准备官方 HF 格式的 0.6B/1.7B 模型，在设置选择目录或使用 --model")
    return checks

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=None)
    parser.add_argument("--json",action="store_true")
    args=parser.parse_args();checks=inspect(args.model)
    if args.json:print(json.dumps(checks,ensure_ascii=False,indent=2))
    else:
        for r in checks:print(("[OK] " if r["ready"] else "[缺] ")+r["check"]+("："+r["action"] if r["action"] else ""))
    return 0 if all(r["ready"] for r in checks) else 1
if __name__=="__main__":raise SystemExit(main())
