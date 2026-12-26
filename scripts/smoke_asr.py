"""Opt-in model compatibility smoke. Uses synthetic speech in RAM, CPU only, no network."""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        parser.error("ffmpeg with libflite support is required")
    # Never download or select a GPU even if those settings exist in this environment.
    os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src" / "loud_dictation"))
    sys.path.insert(0, str(ROOT))
    from dictation_model_config import local_asr_directory
    model, variant, _ = local_asr_directory(args.model, details=True)
    # TestClient calls the real HTTP app in-process; it never binds a public port.
    import torch
    from fastapi.testclient import TestClient
    from workers.asr_hf import app
    torch.set_num_threads(2)
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "flite=text='one two three':voice=slt", "-ar", "16000", "-ac", "1",
        "-f", "f32le", "pipe:1"
    ], timeout=20)
    with TestClient(app) as client:
        loaded = False
        try:
            check = client.get("/health")
            assert check.status_code == 200 and not check.json()["loaded"]
            response = client.post("/load", json={"model_dir": model, "device":"cpu"})
            assert response.status_code == 200, "load failed"
            loaded = True
            assert response.json()["device"] == "cpu"
            assert response.json()["personal_adapter"]["version"] == "base"
            response = client.post("/transcribe", content=pcm,
                                   headers={"Content-Type":"application/octet-stream"})
            assert response.status_code == 200, "transcription failed"
            data = response.json()
            assert isinstance(data["text"], str) and data["text"].strip(), "expected speech output"
            assert data["asr_meta"]["eos"] and not data["asr_meta"]["truncated"]
            # We intentionally make no accuracy assertion about synthetic generated text.
        finally:
            if loaded:
                response = client.post("/unload")
                assert response.status_code == 200 and not response.json()["loaded"], "unload failed"
    print(f"Qwen3-ASR-{variant} load=cpu transcribe=200 eos=1 unload=1 (synthetic)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
