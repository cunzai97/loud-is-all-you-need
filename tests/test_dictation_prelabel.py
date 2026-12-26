"""Synthetic prelabel validation; no live database, GPU, model or external service."""
import contextlib
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch
import uuid
from dictation_prelabel import (
    LocalServerProof, PrelabelError, checked_draft, endpoint_url,
    pending, pending_count, store_candidate, load_latest, remove_for_sample,
    request_answer, main,
)

RAW = "嗯，我我想用青问模型，然后不要改数字十二。"
GOOD = {
    "edits": [{"from":"青问","to":"清问","occurrence":1,"kind":"homophone"}],
    "uncertain":[{"text":"十二","occurrence":1,"reason":"numeric"}],
}

class Tests(unittest.TestCase):
    def test_structured_and_verbatim(self):
        x=checked_draft(RAW,GOOD)
        self.assertEqual(x["candidate"],RAW.replace("青问","清问"))
        self.assertFalse(x["verified"])
        self.assertEqual(x["label_origin"],"machine_text_only")
        self.assertEqual(x["uncertain"][0]["source"],"十二")

    def test_reject_smoothing_and_cross_chunk(self):
        for old,new in [
            ("嗯",""),("我我","我"),("然后","接着"),("不要","要"),("十二","十"),
            ("模型，然后","模型"),("不在本段原稿","其他片段"),("青问","清问增加好几个字"),
        ]:
            with self.subTest(old=old,new=new):
                with self.assertRaises(PrelabelError):
                    checked_draft(RAW,{"edits":[{"from":old,"to":new,"occurrence":1,"kind":"homophone"}],"uncertain":[]})
        with self.assertRaises(PrelabelError):checked_draft(RAW,{"candidate":"重写整轮输入"})
        with self.assertRaises(PrelabelError):checked_draft(RAW,{"edits":[GOOD["edits"][0],GOOD["edits"][0]],"uncertain":[]})

    def test_endpoint_strict(self):
        self.assertEqual(endpoint_url("http://127.0.0.1:1234/v1")[0],"http://127.0.0.1:1234/v1/chat/completions")
        self.assertEqual(endpoint_url("http://[::1]:1234/v1/")[2],1234)
        for bad in (
            "http://localhost:1234/v1","http://example.invalid:1234/v1","https://127.0.0.1:1234/v1",
            "http://127.0.0.1:1234/v1?a=1","http://user@127.0.0.1:1234/v1","http://127.0.0.1:1234/v1/other",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(PrelabelError):endpoint_url(bad)

    def mock_proof(self,root,ipv6=False):
        pid=2491;p=root/str(pid);(p/"fd").mkdir(parents=True);(p/"net").mkdir()
        binary=root/"llama-server";binary.write_bytes(b"\x7fELFsynthetic-fixture")
        gguf=root/"fixture.gguf";gguf.write_bytes(b"GGUF synthetic fixture, not weights")
        (p/"exe").symlink_to(binary);(p/"cwd").symlink_to(root)
        (p/"stat").write_text(f"{pid} (llama-server) "+" ".join(["S"]+["0"]*18+["42"]))
        (p/"cmdline").write_bytes(("llama-server\0-m\0"+str(gguf)+"\0").encode())
        (p/"fd"/"1").symlink_to("socket:[123]")
        addr="00000000000000000000000001000000" if ipv6 else "0100007F"
        tab=p/"net"/("tcp6" if ipv6 else "tcp")
        tab.write_text("header\n   0: "+addr+":1337 00000000:0000 0A 00:00 00:00 0 1000 0 123\n")
        proof=LocalServerProof(pid,"http://[::1]:4919/v1" if ipv6 else "http://127.0.0.1:4919/v1")
        proof.proc=root
        return proof, p, tab

    def test_process_proofs(self):
        with tempfile.TemporaryDirectory() as d:
            for ipv6 in (False,True):
                r=Path(d)/str(ipv6);r.mkdir()
                pr,p,tab=self.mock_proof(r,ipv6)
                self.assertTrue(pr.verify());self.assertTrue(pr.verify())
                (p/"stat").write_text((p/"stat").read_text().rsplit(" ",1)[0]+" 43")
                with self.assertRaises(PrelabelError):pr.verify()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pr,p,tab=self.mock_proof(root)
            (p/"cmdline").write_bytes((p/"cmdline").read_bytes()+b"--rpc\0other-host\0")
            with self.assertRaises(PrelabelError):pr.verify()
            (p/"cmdline").write_bytes(b"llama-server\0--model-url\0remote\0")
            with self.assertRaises(PrelabelError):pr.verify()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pr,p,tab=self.mock_proof(root)
            (root/"fixture.gguf").write_bytes(b"not a GGUF")
            with self.assertRaises(PrelabelError):pr.verify()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pr,p,tab=self.mock_proof(root)
            tab.write_text(tab.read_text()+tab.read_text().splitlines()[1].replace("123","456")+"\n")
            with self.assertRaises(PrelabelError):pr.verify()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pr,p,tab=self.mock_proof(root)
            (p/"fd"/"1").unlink()
            with self.assertRaises(PrelabelError):pr.verify()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pr,p,tab=self.mock_proof(root)
            other=root/"python-proxy";other.write_bytes(b"\x7fELFsynthetic")
            (p/"exe").unlink();(p/"exe").symlink_to(other)
            with self.assertRaises(PrelabelError):pr.verify()

    @contextlib.contextmanager
    def http_fixture(self, redirect=False):
        seen=[]
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self,*_):pass
            def do_POST(self):
                seen.append((self.path,json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                if redirect:
                    self.send_response(302);self.send_header("Location",f"http://127.0.0.1:{self.server.server_port}/forbidden");self.end_headers();return
                payload=json.dumps({"choices":[{"message":{"content":json.dumps(GOOD)}}]}).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(payload)));self.end_headers();self.wfile.write(payload)
            def do_GET(self):
                seen.append((self.path,None));self.send_response(500);self.end_headers()
        server=http.server.ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        endpoint=f"http://127.0.0.1:{server.server_port}/v1"
        class SyntheticProof:
            def __init__(self):self.url=endpoint_url(endpoint)[0]
            def verify(self):return True  # test-only injection, never exposed by CLI
        try:yield endpoint,seen,SyntheticProof()
        finally:server.shutdown();server.server_close();thread.join(2)

    def test_http_no_proxy_no_redirect(self):
        with self.http_fixture() as (endpoint,seen,proof):
            with patch.dict(os.environ,{"http_proxy":"http://127.0.0.1:1","HTTP_PROXY":"http://127.0.0.1:1","NO_PROXY":"","no_proxy":""}):
                self.assertEqual(request_answer(RAW,"fake-model",proof),GOOD)
            self.assertEqual(len(seen),1)
            self.assertEqual(seen[0][0],"/v1/chat/completions")
            body=seen[0][1]
            self.assertEqual(json.loads(body["messages"][1]["content"]),{"raw":RAW})
            self.assertFalse(body["stream"])
            # Actual Python HTTP fixture is not a verified native model process.
            with self.assertRaises(PrelabelError):LocalServerProof(os.getpid(),endpoint).verify()
        with self.http_fixture(redirect=True) as (_,seen,proof):
            with self.assertRaises(PrelabelError):request_answer(RAW,"fake-model",proof)
            self.assertEqual(len(seen),1) # no redirected request

    @contextlib.contextmanager
    def dataset(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);os.chmod(root,0o700)
            db=root/"dataset.sqlite3";conn=sqlite3.connect(db)
            conn.executescript("PRAGMA user_version=1; CREATE TABLE samples(id TEXT PRIMARY KEY,raw TEXT,pcm_sha256 TEXT,gold_revision INTEGER,review_status TEXT,created_at REAL,gold TEXT,candidate TEXT,delivered TEXT,full_text TEXT);")
            ids=[uuid.uuid4().hex,uuid.uuid4().hex]
            for i,ident in enumerate(ids):
                conn.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?,?)",(ident,RAW,hashlib.sha256(str(i).encode()).hexdigest(),0,"pending",i,"","LIVE_PAIR_SECRET","LIVE_DELIVERY_SECRET","FULL_SESSION_SECRET"))
            conn.commit();conn.close();os.chmod(db,0o600)
            yield root,ids,db

    def test_sidecar_no_gold_and_revision(self):
        with self.dataset() as (root,ids,db):
            before=hashlib.sha256(db.read_bytes()).hexdigest()
            row=pending(root,ids[0]);self.assertEqual(set(row),{"id","raw","pcm_sha256","gold_revision"})
            self.assertTrue(store_candidate(root,row,checked_draft(RAW,GOOD),"fake-model",reserve=5))
            x=load_latest(root,ids[0]);self.assertEqual(x["candidate"],RAW.replace("青问","清问"));self.assertFalse(x["verified"])
            sidecar=next((root/"offline_prelabels"/ids[0]).glob("*.json"))
            self.assertNotIn("LIVE_PAIR_SECRET",sidecar.read_text());self.assertNotIn("FULL_SESSION_SECRET",sidecar.read_text())
            self.assertEqual(hashlib.sha256(db.read_bytes()).hexdigest(),before)
            with sqlite3.connect(db) as con:con.execute("UPDATE samples SET gold_revision=1 WHERE id=?",(ids[0],))
            self.assertIsNone(load_latest(root,ids[0]))
            other=pending(root,ids[1]);self.assertTrue(store_candidate(root,other,checked_draft(RAW,GOOD),"fake-model",reserve=5))
            remove_for_sample(root,ids[0]);self.assertFalse(sidecar.exists());self.assertIsNotNone(load_latest(root,ids[1]))

    def test_cli_plan_and_mocked_execution(self):
        with self.dataset() as (root,ids,db),self.http_fixture() as (endpoint,seen,proof):
            with contextlib.redirect_stdout(io.StringIO()) as plan:
                main(["--dataset",str(root)])
            self.assertFalse(seen);self.assertFalse((root/"offline_prelabels").exists())
            self.assertEqual(json.loads(plan.getvalue())["pending"],2)
            with patch("dictation_prelabel.LocalServerProof",return_value=proof),contextlib.redirect_stdout(io.StringIO()):
                main(["--dataset",str(root),"--endpoint",endpoint,"--server-pid","9999","--model","fake","--limit","1","--reserve-gib","5","--execute"])
            self.assertEqual(len(seen),1);self.assertEqual(json.loads(seen[0][1]["messages"][1]["content"]),{"raw":RAW})
            with sqlite3.connect(db) as con:
                self.assertEqual(con.execute("SELECT count(*) FROM samples WHERE gold!='' OR review_status!='pending'").fetchone()[0],0)
            self.assertIsNotNone(load_latest(root,ids[1]))
            # A second batch skips the already prepared latest sample and reaches
            # the older pending one; it never asks the model for the same revision again.
            with patch("dictation_prelabel.LocalServerProof",return_value=proof),contextlib.redirect_stdout(io.StringIO()):
                main(["--dataset",str(root),"--endpoint",endpoint,"--server-pid","9999","--model","fake","--limit","1","--reserve-gib","5","--execute"])
            self.assertEqual(len(seen),2)
            self.assertIsNotNone(load_latest(root,ids[0]))

if __name__=="__main__":unittest.main(verbosity=2)
