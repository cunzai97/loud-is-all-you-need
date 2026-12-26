"""Synthetic release smoke tests: no desktop, network, production data, model or microphone."""
import os, io, sys, unittest, tempfile, pathlib, subprocess, json, hashlib
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dictation_menu_preview import preview
from dictation_history_hotkeys import migrate, parse
from dictation_training_data import Dataset, encode_pcm, ensure_private, StorageError
from dictation_polish import append_history, PrefsStore, LLMPolisher
from workers.asr_personal_adapter import apply

class DesktopSourceTests(unittest.TestCase):
    def test_bidi_and_linebreak_neutralized(self):
        s=preview("初始\n段\u202e结尾");self.assertNotIn("\n",s);self.assertNotIn("\u202e",s);self.assertTrue(s.endswith("结尾"))
    def test_long_and_short(self):
        self.assertEqual(preview("示例"),"示例")
        s=preview("起点"+"中间"*80+"终点");self.assertTrue(s.startswith("起点") and s.endswith("终点") and "…" in s)
    def test_four_keys_and_migration(self):
        self.assertEqual(len(migrate(["","",""])),4)
        for key in "zxcv": self.assertTrue(parse("alt+"+key)[0].startswith("Alt+"))
        with self.assertRaises(ValueError):parse("ctrl+esc")
    def test_no_default_adapter(self):
        self.assertEqual(apply(None,"unused","cpu"),{"version":"base","state":"default"})
    def test_fresh_privacy_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            prefs=PrefsStore(p/"p.json")
            self.assertFalse(prefs.get()["llm_polish"]["enabled"])
            self.assertEqual((p/"p.json").stat().st_mode & 0o777,0o600)
            with patch("dictation_polish.state_dir",lambda:p):
                append_history("synthetic","syn","syn","skip",0)
            self.assertEqual(list(p.rglob("*.jsonl")),[])
            self.assertFalse((p/"missing-corpus").exists())
            with patch("dictation_polish.state_dir",lambda:p):
                append_history("demo","demo","demo","skip",0,persist_enabled=True)
            self.assertTrue((p/"logs"/"dictation_history.jsonl").is_file())
    def test_flac_lossless(self):
        import numpy as np, soundfile as sf
        pcm=np.arange(8192,dtype="<i2").tobytes();f=encode_pcm(pcm)
        self.assertEqual(f[:4],b"fLaC")
        got,sr=sf.read(io.BytesIO(f),dtype="int16");self.assertEqual(sr,16000)
        self.assertEqual(got.astype("<i2").tobytes(),pcm)
    def test_private_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"corpus";d=Dataset(root=root,mount=None,reserve=0)
            self.assertFalse(d.enabled());self.assertFalse(root.exists())
            d.set_enabled(True);self.assertTrue(d.enabled());ensure_private(root,True);ensure_private(d.db)
            d.set_enabled(False);self.assertFalse(d.enabled())
    def test_safe_compat_defaults(self):
        cfg=PrefsStore
        self.assertEqual(LLMPolisher._model_entries({"base_url":""}),[])
    def test_headless_entry(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as t:
            env={**os.environ,"HOME":t,"DISPLAY":"","SLASH_GUI_PYTHON":sys.executable,"PYTHONDONTWRITEBYTECODE":"1"}
            p=subprocess.run([str(root/"dictation.sh"),"--help"],cwd=t,env=env,capture_output=True,text=True,timeout=15)
            self.assertEqual(p.returncode,0,p.stderr);self.assertIn("--asr-device",p.stdout)
            p=subprocess.run([str(root/"dictation.sh")],cwd=t,env=env,capture_output=True,text=True,timeout=10)
            self.assertEqual(p.returncode,2);self.assertIn("X11",p.stderr)
            self.assertEqual(list(Path(t).iterdir()),[])
if __name__=="__main__": unittest.main()
