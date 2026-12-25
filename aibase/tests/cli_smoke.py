#!/usr/bin/env python3
"""CLI contract smoke tests. Python stdlib only; local fake HTTP, no API key needed.
Run: python3 tests/cli_smoke.py --binary ./bin/ai-base
Tests write only into TemporaryDirectory and never contact a real model.
"""
import argparse
import http.server
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "bin" / "ai-base"
REQUESTS = []
REQUEST_LOCK = threading.Lock()
WAITING = threading.Event()
RELEASE = threading.Event()


class FakeOpenAI(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with REQUEST_LOCK:
            REQUESTS.append(body)
        messages = body["messages"]
        prompt = next((m.get("content", "") for m in reversed(messages)
                       if m.get("role") == "user"), "")
        if prompt == "FAIL":
            payload = json.dumps({"error": {"message": "intentional failure"}}).encode()
            self.send_response(400)
        else:
            tool = None
            if messages and messages[-1].get("role") != "tool":
                if prompt == "WRITE":
                    tool = ("write", {"path": "written.txt", "content": "approved"})
                elif prompt == "ASK":
                    tool = ("ask", {"questions": [{"question": "Pick a word"}]})
                elif prompt == "SHELL":
                    tool = ("bash", {"command": "printf safe"})
            if tool:
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_test", "type": "function", "function": {
                        "name": tool[0], "arguments": json.dumps(tool[1])}}]}
            else:
                message = {"role": "assistant", "content": "中文 hello\x1b[31mred\x1b[0m\u009bZ\r\b\x07"}
            payload = json.dumps({"id": "test", "object": "chat.completion",
                                  "choices": [{"index": 0, "message": message,
                                               "finish_reason": "tool_calls" if tool else "stop"}],
                                  "usage": {"prompt_tokens": 10, "completion_tokens": 3}}).encode()
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.flush()
                if prompt == "WAIT":
                    WAITING.set()
                    RELEASE.wait(timeout=10)
                delta = dict(message)
                if tool:
                    delta["tool_calls"][0]["index"] = 0
                chunks = [
                    {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls" if tool else "stop"}]},
                    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3}},
                ]
                try:
                    for chunk in chunks:
                        self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class Client:
    def __init__(self, args, env):
        self.process = subprocess.Popen([str(BINARY), *args], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, env=env, bufsize=1)
        self.events = queue.Queue()
        self.all_events = []
        self.errors = []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.error_reader = threading.Thread(target=self._read_errors, daemon=True)
        self.error_reader.start()

    def _read_errors(self):
        self.errors.append(self.process.stderr.read())

    def _read(self):
        for line in self.process.stdout:
            try:
                event = json.loads(line)
            except Exception as error:
                event = {"type": "INVALID_STDOUT", "line": line, "error": str(error)}
            self.all_events.append(event)
            self.events.put(event)
        self.events.put({"type": "EOF"})

    def send(self, value):
        self.process.stdin.write(json.dumps(value) + "\n")
        self.process.stdin.flush()

    def until(self, wanted):
        deadline = time.monotonic() + 10
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError("deadline waiting for " + wanted)
            event = self.events.get(timeout=remaining)
            if event["type"] == wanted:
                return event
            if event["type"] in ("EOF", "INVALID_STDOUT"):
                raise AssertionError("unexpected CLI output: " + repr(event))

    def finish(self, close=True):
        if close:
            self.process.stdin.close()
        code = self.process.wait(timeout=10)
        self.reader.join(timeout=2)
        self.error_reader.join(timeout=2)
        errors = "".join(self.errors)
        if any(e.get("type") == "INVALID_STDOUT" for e in self.all_events):
            raise AssertionError(self.all_events)
        return code, errors

    def cleanup(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=5)
        self.reader.join(timeout=2)
        self.error_reader.join(timeout=2)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream and not stream.closed:
                stream.close()


class CLISmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ai-base-cli-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "workspace"
        self.cwd.mkdir()
        self.data = self.root / "private"
        self.env = dict(os.environ, AI_BASE_URL=self.url, AI_BASE_MODEL="fake",
                        AI_BASE_API_KEY="do-not-persist-this-secret", AI_BASE_HOME=str(self.data))
        self.base = ["--cwd", str(self.cwd), "--no-stream"]
        with REQUEST_LOCK:
            REQUESTS.clear()
        WAITING.clear()
        RELEASE.clear()
        self.addCleanup(RELEASE.set)

    def run_cli(self, options=(), prompt=None, stdin=None):
        args = [str(BINARY), *self.base, *options]
        if prompt is not None:
            args += ["--", prompt]
        return subprocess.run(args, input=stdin, text=True, capture_output=True,
                              timeout=15, env=self.env)

    def client(self, extra=()):
        client = Client([*self.base, "--jsonl", *extra], self.env)
        self.addCleanup(client.cleanup)
        return client

    def saved(self, session_id=None):
        if session_id is None:
            session_id = (self.data / "last-session").read_text().strip()
        path = self.data / "sessions" / (session_id + ".json")
        return path, json.loads(path.read_text())

    def test_help_version_and_reject_key(self):
        for option in ("--help", "--version"):
            result = self.run_cli([option])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("ai-base", result.stdout)
        self.assertFalse(self.data.exists())
        self.assertEqual(self.run_cli(["--api-key", "bad"]).returncode, 2)
        result = self.run_cli(["--jsonl", "--help"])
        self.assertEqual(json.loads(result.stdout)["type"], "help")
        result = self.run_cli(["--model", "--jsonl", "--help"])
        self.assertIn("Usage:", result.stdout)
        result = self.run_cli(["--cwd", "/nonexistent-ai-base-test-cwd", "--", "--jsonl"])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")

    def test_read_only_explicit_registration(self):
        result = self.run_cli(["--tools", "read-only"], prompt="HELLO")
        self.assertEqual(result.returncode, 0, result.stderr)
        with REQUEST_LOCK:
            names = {tool["function"]["name"] for tool in REQUESTS[-1].get("tools", [])}
        self.assertTrue({"read", "list", "grep", "ask"}.issubset(names))
        self.assertFalse({"write", "replace", "delete", "bash"} & names)

    def test_default_no_tools_private_session_and_sanitization(self):
        result = self.run_cli(prompt="HELLO")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("中文", result.stdout)
        for control in ("\x1b", "\r", "\b", "\x07", "\u009b"):
            self.assertNotIn(control, result.stdout)
        with REQUEST_LOCK:
            self.assertFalse(REQUESTS[-1].get("tools"))
        path, saved = self.saved()
        self.assertEqual(saved["cwd"], str(self.cwd))
        self.assertEqual(saved["version"], 1)
        self.assertTrue(saved["messages"])
        for p in [self.data, self.data / "sessions", path]:
            self.assertEqual(p.stat().st_mode & 0o077, 0, str(p))
        for p in self.data.rglob("*"):
            if p.is_file():
                self.assertNotIn(self.env["AI_BASE_API_KEY"], p.read_text())

    def test_non_tty_entire_stdin_and_restore_cwd(self):
        result = self.run_cli(stdin="first line\nsecond line\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        with REQUEST_LOCK:
            user = next(m for m in REQUESTS[-1]["messages"] if m["role"] == "user")
            self.assertEqual(user["content"], "first line\nsecond line\n")
        path, before = self.saved()
        result = self.run_cli(["--session", "last", "--cwd", "/nonexistent-ai-base-test-cwd"], prompt="HELLO")
        self.assertEqual(result.returncode, 0, result.stderr)
        after = json.loads(path.read_text())
        self.assertEqual(after["id"], before["id"])
        self.assertEqual(after["cwd"], str(self.cwd))
        self.assertGreater(len(after["messages"]), len(before["messages"]))

    def test_stdin_preserves_leading_blank_lines(self):
        result = self.run_cli(stdin="\n\nhello\r\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        with REQUEST_LOCK:
            user = next(m for m in REQUESTS[-1]["messages"] if m["role"] == "user")
            self.assertEqual(user["content"], "\n\nhello\r\n")

    def test_empty_restore_is_error_without_overwriting_pointer(self):
        self.assertEqual(self.run_cli(prompt="HELLO").returncode, 0)
        pointer = self.data / "last-session"
        pointer.write_text("\n")
        before_files = sorted(self.data.rglob("*.json"))
        self.assertEqual(self.run_cli(["--session", "last"], prompt="HELLO").returncode, 2)
        self.assertEqual(pointer.read_text(), "\n")
        self.assertEqual(sorted(self.data.rglob("*.json")), before_files)
        self.assertEqual(self.run_cli(["--session", ""], prompt="HELLO").returncode, 2)
        self.assertEqual(pointer.read_text(), "\n")

    def test_default_sse_stream_and_http_cancellation(self):
        args = ["--cwd", str(self.cwd), "--jsonl"]
        client = Client(args, self.env)
        self.addCleanup(client.cleanup)
        client.until("session")
        client.send({"type": "prompt", "text": "HELLO"})
        self.assertEqual(client.until("cli_run_end")["status"], "completed")
        client.send({"type": "prompt", "text": "WAIT"})
        self.assertTrue(WAITING.wait(timeout=5), "fake server not entered")
        started = time.monotonic()
        client.process.send_signal(signal.SIGINT)
        self.assertEqual(client.until("cli_run_end")["status"], "cancelled")
        self.assertLess(time.monotonic() - started, 3, "HTTP cancellation did not interrupt transport")
        self.assertEqual(client.finish()[0], 130)
        RELEASE.set()
        self.assertTrue(self.saved()[1]["messages"])
        with REQUEST_LOCK:
            self.assertTrue(REQUESTS[0].get("stream"))

    def test_disconnect_during_stream_saves_partial_session(self):
        process = subprocess.Popen([str(BINARY), "--cwd", str(self.cwd), "--jsonl"],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, env=self.env)
        def cleanup():
            RELEASE.set()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            for stream in (process.stdin, process.stdout, process.stderr):
                if not stream.closed:
                    stream.close()
        self.addCleanup(cleanup)
        self.assertEqual(json.loads(process.stdout.readline())["type"], "session")
        process.stdin.write(json.dumps({"type": "prompt", "text": "WAIT"}) + "\n")
        process.stdin.flush()
        self.assertTrue(WAITING.wait(timeout=5), "fake server not entered")
        process.stdout.close()
        RELEASE.set()
        self.assertEqual(process.wait(timeout=10), 2, process.stderr.read())
        self.assertTrue(self.saved()[1]["messages"])

    def test_jsonl_new_session_and_raw_output(self):
        client = self.client()
        old = client.until("session")["id"]
        client.send({"type": "prompt", "text": "HELLO"})
        done = client.until("cli_run_end")
        self.assertEqual(done["status"], "completed")
        self.assertIn("\x1b", done["answer"])
        client.send({"type": "new"})
        new = client.until("session")["id"]
        self.assertNotEqual(old, new)
        client.send({"type": "session"})
        self.assertEqual(client.until("session")["id"], new)
        self.assertEqual(client.finish()[0], 0)

    def test_non_tty_danger_denied_and_yes_warning(self):
        result = self.run_cli(["--tools", "workspace"], prompt="WRITE")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.cwd / "written.txt").exists())
        self.assertIn("denied", result.stderr.lower())
        result = self.run_cli(["--tools", "workspace", "--yes"], prompt="WRITE")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.cwd / "written.txt").read_text(), "approved")
        self.assertIn("WARNING", result.stderr)

    def test_jsonl_approval_and_ask_correlated(self):
        client = self.client(["--tools", "workspace"])
        client.until("session")
        client.send({"type": "prompt", "text": "WRITE"})
        approval = client.until("approval_request")
        client.send({"type": "approval", "request_id": approval["request_id"], "approved": True})
        self.assertEqual(client.until("cli_run_end")["status"], "completed")
        self.assertTrue((self.cwd / "written.txt").exists())
        client.send({"type": "prompt", "text": "ASK"})
        ask = client.until("ask_request")
        self.assertNotEqual(approval["request_id"], ask["request_id"])
        client.send({"type": "answer", "request_id": ask["request_id"], "text": "orange"})
        self.assertEqual(client.until("cli_run_end")["status"], "completed")
        self.assertEqual(client.finish()[0], 0)
        _, saved = self.saved()
        self.assertTrue(any(m.get("role") == "tool" and "orange" in m.get("content", "")
                            for m in saved["messages"]))

    def test_misaligned_prompt_and_wrong_id_fail_without_execution(self):
        for bad in ({"type": "prompt", "text": "must not run"},
                    {"type": "approval", "request_id": "wrong", "approved": True}):
            client = self.client(["--tools", "workspace"])
            client.until("session")
            client.send({"type": "prompt", "text": "WRITE"})
            client.until("approval_request")
            client.send(bad)
            self.assertEqual(client.until("cli_run_end")["status"], "failed")
            self.assertEqual(client.finish()[0], 2)
            self.assertFalse((self.cwd / "written.txt").exists())
            _, saved = self.saved()
            self.assertFalse(any(m.get("content") == "must not run" for m in saved["messages"]))

    def test_lock_and_invalid_session_do_not_overwrite(self):
        client = self.client()
        session_id = client.until("session")["id"]
        path, _ = self.saved(session_id)
        before = path.read_bytes()
        result = self.run_cli(["--session", session_id], prompt="HELLO")
        self.assertEqual(result.returncode, 2)
        self.assertIn("locked", result.stderr)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(client.finish()[0], 0)
        saved = json.loads(before)
        saved["cwd"] = "/nonexistent-ai-base-test-cwd"
        path.write_text(json.dumps(saved))
        invalid_before = path.read_bytes()
        self.assertEqual(self.run_cli(["--session", session_id], prompt="HELLO").returncode, 2)
        self.assertEqual(path.read_bytes(), invalid_before)
        self.assertEqual(self.run_cli(["--session", "../escape"], prompt="HELLO").returncode, 2)

    def test_failure_step_limit_and_cancellation_save(self):
        result = self.run_cli(prompt="FAIL")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertTrue(self.saved()[1]["messages"])
        result = self.run_cli(["--tools", "workspace", "--max-steps", "1", "--yes"], prompt="WRITE")
        self.assertEqual(result.returncode, 1, result.stderr)
        _, limited = self.saved()
        self.assertTrue(limited["messages"])
        self.assertTrue(any(m.get("role") == "tool" for m in limited["messages"]))
        (self.cwd / "written.txt").unlink(missing_ok=True)
        client = self.client(["--tools", "workspace"])
        client.until("session")
        client.send({"type": "prompt", "text": "WRITE"})
        client.until("approval_request")
        client.process.send_signal(signal.SIGINT)
        self.assertEqual(client.until("cli_run_end")["status"], "cancelled")
        self.assertEqual(client.finish()[0], 130)
        self.assertTrue(self.saved()[1]["messages"])
        self.assertFalse((self.cwd / "written.txt").exists())

    def test_interrupted_checkpoint_cannot_be_laundered_by_prompt(self):
        client = self.client(["--tools", "workspace", "--yes", "--max-steps", "1"])
        info = client.until("session")
        client.send({"type": "prompt", "text": "WRITE"})
        self.assertEqual(client.until("cli_run_end")["status"], "step_limit")
        client.finish()
        path, saved = self.saved()
        saved["state"] = "running"
        saved["last_run"] = {"status": "running", "resumable": False}
        path.write_text(json.dumps(saved))
        with REQUEST_LOCK:
            before = len(REQUESTS)
        restored = self.client(["--session", info["id"], "--tools", "workspace", "--yes"])
        restored.until("session")
        for request in ({"type": "prompt", "text": ""}, {"type": "resume"},
                        {"type": "prompt", "text": "WRITE"}):
            restored.send(request)
            end = restored.until("cli_run_end")
            self.assertEqual(end["status"], "blocked")
            self.assertEqual(end["error_code"], "execution_interrupted")
            self.assertFalse(end["resumable"])
            self.assertEqual(json.loads(path.read_text()), saved)
        restored.send({"type": "compact"})
        self.assertFalse(restored.until("cli_compact_end")["ok"])
        self.assertEqual(restored.finish()[0], 2)
        self.assertEqual(json.loads(path.read_text()), saved)
        with REQUEST_LOCK:
            self.assertEqual(len(REQUESTS), before)

    def test_compact_and_explicit_shell(self):
        client = self.client(["--shell", "--yes"])
        client.until("session")
        client.send({"type": "prompt", "text": "SHELL"})
        self.assertEqual(client.until("cli_run_end")["status"], "completed")
        _, saved = self.saved()
        self.assertTrue(any(m.get("role") == "tool" and "safe" in m.get("content", "")
                            for m in saved["messages"]))
        client.send({"type": "compact"})
        self.assertTrue(client.until("cli_compact_end")["ok"])
        self.assertEqual(client.finish()[0], 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BINARY)
    args, remaining = parser.parse_known_args()
    BINARY = args.binary.resolve()
    if not BINARY.is_file():
        parser.error(f"CLI binary does not exist: {BINARY}; build the project first")
    unittest.main(argv=[__file__, *remaining])
