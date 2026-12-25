#!/usr/bin/env python3
"""OpenAI adapter / example assembly contracts against existing static binaries.

Run: python3 tests/model_smoke.py --bin-dir ./bin
Python stdlib only; never builds, installs packages, or contacts a real model.
Each test uses loopback HTTP and a temporary workspace/HOME/AI_BASE_HOME.
CLI requests use --cwd and JSONL; examples have positional arguments instead
(ic-agent takes its workspace as argument 2). Subprocess cwd is also isolated.

SSE is genuinely split into deltas and HTTP transfer chunks, including splits
inside UTF-8, JSON, data: prefixes and CRLF. These are wire/parser contracts, not
wall-clock streaming/latency claims. Tool execution is verified by real local
outputs/side effects and the next HTTP request, not a canned final answer alone.
On failure, the exact captured HTTP requests/responses and process output are
printed. No production source, other tests, or persistent user data are touched.
"""
import argparse
from dataclasses import dataclass
import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
DEADLINE = None
IC_NAMES = {"hdl_outline", "ic_project_summary", "report_metrics"}
USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def delta(value, finish=None):
    return {"choices": [{"index": 0, "delta": value, "finish_reason": finish}]}


def tool_call(name, arguments, call_id="call_test"):
    return {"id": call_id, "type": "function", "function": {
        "name": name, "arguments": arguments if isinstance(arguments, str) else encode(arguments)}}


@dataclass(frozen=True)
class Reply:
    body: bytes
    status: int = 200
    sse: bool = False


def json_reply(content="JSON answer", calls=(), finish=None, usage=USAGE):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return Reply(encode({"id": "fake-json", "object": "chat.completion",
                        "choices": [{"index": 0, "message": message,
                                     "finish_reason": finish or ("tool_calls" if calls else "stop")}],
                        "usage": usage}).encode("utf-8"))


def raw_json_reply(message, finish="stop", usage=USAGE, omit_finish=False):
    choice = {"index": 0, "message": message}
    if not omit_finish:
        choice["finish_reason"] = finish
    return Reply(encode({"choices": [choice], "usage": usage}).encode("utf-8"))


def http_error(status, text):
    return Reply(encode({"error": {"message": text}}).encode("utf-8"), status)


def sse_reply(events):
    # Comments / event fields are valid SSE and must not become answer text.
    wire = ": keep-alive\r\nevent: message\r\n\r\n"
    for event in events:
        wire += "data: " + (event if isinstance(event, str) else encode(event)) + "\r\n\r\n"
    return Reply(wire.encode("utf-8"), sse=True)


def sse_answer(content="SSE answer", usage=USAGE):
    return sse_reply([delta({"role": "assistant"}), delta({"content": content[:2]}),
                      delta({"content": content[2:]}), delta({}, "stop"),
                      {"choices": [], "usage": usage}, "[DONE]"])


def sse_calls(calls, finish="tool_calls"):
    parts = [dict(call, index=i) for i, call in enumerate(calls)]
    return sse_reply([delta({"role": "assistant", "tool_calls": parts}),
                      delta({}, finish), {"choices": [], "usage": USAGE}, "[DONE]"])


class FakeOpenAI(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        record = {"method": "POST", "path": self.path,
                  "headers": dict(self.headers), "raw_body": raw.decode("utf-8", "replace")}
        try:
            record["body"] = json.loads(raw)
        except (ValueError, UnicodeError) as error:
            record["parse_error"] = str(error)
        with self.server.lock:
            index = len(self.server.requests)
            self.server.requests.append(record)
            if index < len(self.server.plan):
                reply = self.server.plan[index]
            else:
                # Fail closed; unexpected extra turns must never silently pass.
                self.server.unexpected.append(record)
                reply = http_error(400, "unexpected extra fake model request")
        record["response"] = {"status": reply.status, "sse": reply.sse,
                              "wire": reply.body.decode("utf-8", "replace")}
        self.send_response(reply.status)
        self.send_header("Content-Type", "text/event-stream" if reply.sse else "application/json")
        self.send_header("Connection", "close")
        if reply.sse:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(len(reply.body)))
        self.end_headers()
        self.close_connection = True
        try:
            if not reply.sse:
                self.wfile.write(reply.body)
            else:
                # HTTP chunk boundaries deliberately differ from SSE boundaries.
                # One-byte chunks ensure CR/LF and multibyte text are split, too.
                sizes = (1, 2, 5, 13, 3, 29, 7)
                offset = count = 0
                while offset < len(reply.body):
                    size = sizes[count % len(sizes)]
                    part = reply.body[offset:offset + size]
                    self.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
                    self.wfile.flush()
                    offset += len(part)
                    count += 1
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Adapter may close immediately when a malformed stream is rejected.
            record["client_closed"] = True


class ModelSmoke(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ai-base-model-smoke-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "workspace"
        self.cwd.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.traces = []
        self.invocations = 0
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
        self.server.daemon_threads = True
        self.server.lock = threading.Lock()
        self.server.plan = []
        self.server.requests = []
        self.server.unexpected = []
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.env = dict(os.environ, HOME=str(self.home), AI_BASE_HOME=str(self.root / "private"),
                        AI_BASE_URL=self.origin + "/v1", AI_BASE_MODEL="fake-contract-model",
                        AI_BASE_API_KEY="fake-local-key-never-real")
        # Nothing in these binaries needs a proxy; also isolate inherited XDG dirs.
        for key in list(self.env):
            if key.lower().endswith("_proxy"):
                self.env.pop(key)
        self.env["NO_PROXY"] = "127.0.0.1,localhost"
        for name in ("CONFIG", "DATA", "CACHE", "STATE"):
            self.env[f"XDG_{name}_HOME"] = str(self.root / name.lower())

    def tearDown(self):
        # unittest subtests have their own result entries, but share this evidence.
        result = self._outcome.result
        if any(test is self or getattr(test, "test_case", None) is self
               for test, _ in result.failures + result.errors):
            print("\nEXACT LOCAL MODEL EVIDENCE " + self.id() + "\n" +
                  json.dumps(self.traces, ensure_ascii=False, indent=2), file=sys.stderr)

    def invoke(self, replies, binary="ai-base", options=(), base="/v1", prompt="contract prompt", followups=()):
        self.invocations += 1
        # A fresh storage root for every invocation prevents session carry-over.
        env = dict(self.env, AI_BASE_URL=self.origin + base,
                   AI_BASE_HOME=str(self.root / f"private-{self.invocations}"))
        with self.server.lock:
            self.server.plan = list(replies)
            self.server.requests = []
            self.server.unexpected = []
        if binary == "ai-base":
            argv = [str(BIN_DIR / binary), "--cwd", str(self.cwd), "--jsonl",
                    "--max-steps", "4", *options]
            stdin = encode({"type": "prompt", "text": prompt}) + "\n" + "".join(encode(item) + "\n" for item in followups)
        else:
            argv = [str(BIN_DIR / binary), prompt]
            if binary == "ic-agent":
                argv.append(str(self.cwd))
            stdin = ""
        trace = {"argv": argv, "cwd": str(self.cwd), "AI_BASE_HOME": env["AI_BASE_HOME"],
                 "AI_BASE_URL": env["AI_BASE_URL"], "stdin": stdin}
        self.traces.append(trace)
        remaining = DEADLINE - time.monotonic() if DEADLINE else 15
        if remaining <= 0:
            self.fail("suite exceeded its 180-second budget")
        try:
            process = subprocess.run(argv, input=stdin, text=True, encoding="utf-8",
                                     capture_output=True, env=env, cwd=self.cwd,
                                     timeout=min(15, remaining))
        except subprocess.TimeoutExpired as error:
            trace.update(stdout=repr(error.stdout), stderr=repr(error.stderr), timeout=True)
            raise
        finally:
            with self.server.lock:
                trace["requests"] = list(self.server.requests)
        trace.update(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)
        self.assertFalse(self.server.unexpected, "unexpected model turn (see exact evidence)")
        self.assertEqual(len(trace["requests"]), len(replies), "missing model turn (see exact evidence)")
        for request in trace["requests"]:
            self.assertNotIn("parse_error", request)
            self.assertEqual(request["body"]["model"], "fake-contract-model")
            self.assertEqual(request["headers"].get("Authorization"), "Bearer fake-local-key-never-real")
        events = []
        if binary == "ai-base":
            for line in process.stdout.splitlines():
                event = json.loads(line)  # Non-JSON stdout is a real test failure.
                self.assertIsInstance(event, dict)
                self.assertIsInstance(event.get("type"), str)
                events.append(event)
            self.assertEqual(len(self.of_type(events, "cli_run_end")), 1 + sum(item["type"] in ("prompt", "resume") for item in followups))
            self.assertEqual(len(self.of_type(events, "run_end")), 1 + sum(item["type"] in ("prompt", "resume") for item in followups))
            self.assertEqual(self.of_type(events, "session")[0]["cwd"], str(self.cwd))
            self.assertFalse(self.of_type(events, "error"))
        return process, events, [request["body"] for request in trace["requests"]]

    @staticmethod
    def of_type(events, name):
        return [event for event in events if event["type"] == name]

    def completed(self, process, events, answer, steps=1, usage=USAGE):
        self.assertEqual(process.returncode, 0, process.stderr)
        for name in ("run_end", "cli_run_end"):
            end = self.of_type(events, name)[0]
            self.assertEqual(end["status"], "completed")
            self.assertEqual(end["answer"], answer)
            self.assertEqual(end["error"], "")
            self.assertEqual(end["steps"], steps)
            self.assertEqual(end["usage"], usage)

    def failed(self, process, events, error=None, retries=0):
        self.assertEqual(process.returncode, 2, process.stderr)
        for name in ("run_end", "cli_run_end"):
            end = self.of_type(events, name)[0]
            self.assertEqual(end["status"], "failed")
            self.assertTrue(end["error"])
            if error is not None:
                self.assertIn(error, end["error"])
            self.assertEqual(end["steps"], 0)
        self.assertFalse(self.of_type(events, "tool_start"))
        self.assertFalse(self.of_type(events, "tool_result"))
        self.assertEqual(len(self.of_type(events, "retry")), retries)

    def test_base_url_paths_and_nonstream_json(self):
        cases = [("/v1", "/v1/chat/completions"), ("/api", "/api/chat/completions"),
                 ("/v1/chat/completions", "/v1/chat/completions"),
                 ("/api/chat/completions/", "/api/chat/completions"),
                 ("/", "/v1/chat/completions"), ("", "/v1/chat/completions")]
        for base, path in cases:
            with self.subTest(base=base):
                p, events, bodies = self.invoke([json_reply("非流 JSON")], options=["--no-stream"], base=base)
                self.completed(p, events, "非流 JSON")
                self.assertEqual(self.traces[-1]["requests"][0]["path"], path)
                self.assertIs(bodies[0]["stream"], False)
                self.assertNotIn("stream_options", bodies[0])
                self.assertNotIn("tools", bodies[0])
                self.assertFalse(self.of_type(events, "content_delta"))
                self.assertEqual(self.of_type(events, "assistant_message")[0]["usage"], USAGE)

    def test_default_sse_fragmented_reasoning_content_interleaved_calls(self):
        (self.cwd / "a.txt").write_text("alpha\n", encoding="utf-8")
        (self.cwd / "b.txt").write_text("beta\n", encoding="utf-8")
        # Deliberately emit index 1 before index 0; function names and args both split.
        def part(index, name=None, arguments=None, call_id=None):
            value = {"index": index, "function": {}}
            if call_id is not None:
                value["id"] = call_id
                value["type"] = "function"
            if name is not None:
                value["function"]["name"] = name
            if arguments is not None:
                value["function"]["arguments"] = arguments
            return value
        first = sse_reply([
            delta({"role": "assistant"}), delta({"reasoning_content": "先想"}),
            delta({"content": "先"}),
            delta({"tool_calls": [part(1, "re", '{"path":"b', "call_b")]}),
            delta({"tool_calls": [part(0, "r", '{"path":"', "call_a")]}),
            delta({"reasoning_content": "再读"}),
            delta({"tool_calls": [part(1, "ad", '.txt",')]}),
            delta({"content": "读。"}),
            delta({"tool_calls": [part(0, "ead", 'a.txt"}'), part(1, arguments='"limit":1}')]}),
            delta({}, "tool_calls"), {"choices": [], "usage": USAGE}, "[DONE]"])
        second = sse_answer("完成。", {"prompt_tokens": 19, "completion_tokens": 3, "total_tokens": 22})
        p, events, bodies = self.invoke([first, second], options=["--tools", "read-only"])
        self.completed(p, events, "完成。", 2,
                       {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40})
        for body in bodies:
            self.assertIs(body["stream"], True)
            self.assertEqual(body["stream_options"], {"include_usage": True})
            self.assertFalse(IC_NAMES & {t["function"]["name"] for t in body["tools"]})
        self.assertEqual([e["text"] for e in self.of_type(events, "thinking_delta")], ["先想", "再读"])
        self.assertEqual([e["text"] for e in self.of_type(events, "content_delta")], ["先", "读。", "完成", "。"])
        call_deltas = self.of_type(events, "tool_call_delta")
        self.assertEqual([e["index"] for e in call_deltas], [1, 0, 1, 0, 1])
        expected = [tool_call("read", {"path": "a.txt"}, "call_a"),
                    tool_call("read", {"path": "b.txt", "limit": 1}, "call_b")]
        message = self.of_type(events, "assistant_message")[0]
        self.assertEqual(message["message"], {"role": "assistant", "content": "先读。",
                                              "reasoning_content": "先想再读", "tool_calls": expected})
        self.assertEqual(message["usage"], USAGE)
        results = self.of_type(events, "tool_result")
        self.assertEqual([(r["id"], r["name"], r["content"], r["is_error"], r["exit_code"]) for r in results],
                         [("call_a", "read", "1: alpha\n", False, 0),
                          ("call_b", "read", "1: beta\n", False, 0)])
        self.assertEqual(bodies[1]["messages"][-3], message["message"])
        self.assertEqual(bodies[1]["messages"][-2:], [
            {"role": "tool", "tool_call_id": r["id"], "name": "read", "content": r["content"]} for r in results])
        self.assertFalse(self.of_type(events, "retry"))

    def test_http_503_before_output_retries_successfully(self):
        p, events, bodies = self.invoke([http_error(503, "temporary upstream failure"), sse_answer("recovered")])
        self.completed(p, events, "recovered")
        self.assertEqual(bodies[0], bodies[1])
        retry = self.of_type(events, "retry")
        self.assertEqual(len(retry), 1)
        self.assertEqual((retry[0]["status"], retry[0]["attempt"]), (503, 2))
        self.assertGreaterEqual(retry[0]["delay_ms"], 0)
        self.assertLess(events.index(retry[0]), events.index(self.of_type(events, "content_delta")[0]))
        self.assertEqual("".join(e["text"] for e in self.of_type(events, "content_delta")), "recovered")

    def test_http_400_is_not_retried(self):
        p, events, _ = self.invoke([http_error(400, "ordinary invalid request")])
        self.failed(p, events, "HTTP 400: ordinary invalid request")
        self.assertFalse(self.of_type(events, "content_delta"))

    def test_usage_option_400_downgrades_without_disabling_stream(self):
        for rejected in ("stream_options", "include_usage"):
            with self.subTest(rejected=rejected):
                p, events, bodies = self.invoke([http_error(400, f"unsupported {rejected}"), sse_answer("fallback")])
                self.completed(p, events, "fallback")
                self.assertEqual(bodies[0]["stream_options"], {"include_usage": True})
                self.assertNotIn("stream_options", bodies[1])
                original = dict(bodies[0])
                original.pop("stream_options")
                self.assertEqual(original, bodies[1])
                self.assertIs(bodies[1]["stream"], True)
                self.assertFalse(self.of_type(events, "retry"))

    def test_usage_fallback_never_replays_observed_output(self):
        error = {"error": {"message": "unsupported include_usage", "status": 400}}
        reply = sse_reply([delta({"role": "assistant", "content": "visible"}), error])
        p, events, _ = self.invoke([reply])
        self.failed(p, events, "unsupported include_usage")
        self.assertEqual("".join(e["text"] for e in self.of_type(events, "content_delta")), "visible")

    def test_authentication_failure_is_not_retried(self):
        for status in (401, 403):
            with self.subTest(status=status):
                p, events, _ = self.invoke([http_error(status, "invalid fake credentials")])
                self.failed(p, events, "invalid fake credentials")
                self.assertEqual(self.of_type(events, "run_end")[0]["error_code"], "authentication")

    def test_context_limit_metadata_is_classified_not_generic_400(self):
        errors = [{"message": "request exceeds token capacity", "code": "context_length_exceeded"},
                  {"message": "request exceeds token capacity", "type": "context_length_exceeded"},
                  {"message": "This model's maximum context length is 4096 tokens"}]
        for error in errors:
            with self.subTest(error=error):
                reply = Reply(encode({"error": error}).encode("utf-8"), 400)
                p, events, _ = self.invoke([reply])
                self.failed(p, events)
                self.assertEqual(self.of_type(events, "run_end")[0]["error_code"], "context_limit")
        p, events, _ = self.invoke([http_error(400, "ordinary invalid request")])
        self.failed(p, events)
        self.assertNotEqual(self.of_type(events, "run_end")[0]["error_code"], "context_limit")

    def test_empty_sse_before_output_has_finite_protocol_retries(self):
        cases = [["[DONE]"], [{"choices": [], "usage": USAGE}, "[DONE]"],
                 [delta({"role": "assistant"}), delta({}, "stop"), "[DONE]"],
                 [delta({"role": "assistant"})]]
        for chunks in cases:
            with self.subTest(chunks=chunks):
                p, events, bodies = self.invoke([sse_reply(chunks)] * 3)
                self.failed(p, events, retries=2)
                self.assertEqual(bodies[0], bodies[1])
                self.assertEqual(bodies[1], bodies[2])
                self.assertFalse(self.of_type(events, "content_delta"))
                self.assertFalse(self.of_type(events, "assistant_message"))

    def test_incomplete_or_malformed_sse_after_output_is_not_retried(self):
        cases = [sse_reply([delta({"role": "assistant", "content": "partial"})]),
                 sse_reply([delta({"content": "partial"}), "{bad json"]),
                 sse_reply([delta({"content": "partial"}), delta({}, ""), "[DONE]"])]
        for reply in cases:
            with self.subTest(wire=reply.body):
                p, events, _ = self.invoke([reply])
                self.failed(p, events)
                self.assertEqual("".join(e["text"] for e in self.of_type(events, "content_delta")), "partial")
                self.assertFalse(self.of_type(events, "assistant_message"))

    def test_bad_json_or_fields_before_output_retry_then_recover(self):
        cases = [(Reply(b"{bad json"), ["--no-stream"]),
                 (sse_reply(["{bad json"]), []),
                 (sse_reply([delta({"content": 123})]), []),
                 (sse_reply([delta({"role": "assistant"}, 123)]), []),
                 (sse_reply([delta({"tool_calls": [{"index": "zero"}]})]), []),
                 (raw_json_reply({"role": "assistant", "content": 123}), ["--no-stream"]),
                 (raw_json_reply({"role": "assistant", "content": "answer"}, finish=123), ["--no-stream"]),
                 (raw_json_reply({"role": "assistant", "content": "answer"}, finish=""), ["--no-stream"]),
                 (raw_json_reply({"role": "assistant", "content": "answer"}, omit_finish=True), ["--no-stream"]),
                 (raw_json_reply({"role": "assistant", "content": "answer", "reasoning_content": 123}), ["--no-stream"])]
        for bad, options in cases:
            with self.subTest(wire=bad.body, options=options):
                good = json_reply("recovered") if options else sse_answer("recovered")
                p, events, bodies = self.invoke([bad, good], options=options)
                self.completed(p, events, "recovered")
                self.assertEqual(bodies[0], bodies[1])
                self.assertEqual(len(self.of_type(events, "retry")), 1)
                self.assertEqual(len(self.of_type(events, "assistant_message")), 1)
                self.assertFalse(self.of_type(events, "tool_start"))

        # Broken optional accounting is normalized, not a reason to replay a valid answer.
        accounting = raw_json_reply({"role": "assistant", "content": "answer"}, usage=[])
        p, events, _ = self.invoke([accounting], options=["--no-stream"])
        self.completed(p, events, "answer", usage={"accounting_incomplete": True})
        self.assertFalse(self.of_type(events, "retry"))

    def test_nonstream_empty_or_wrong_role_has_finite_protocol_retries(self):
        cases = [{}, {"role": "assistant", "content": ""},
                 {"role": "assistant", "content": None},
                 {"role": "assistant", "reasoning_content": "reasoning only"},
                 {"role": "user", "content": "do not silently promote me"},
                 {"role": 42, "content": "bad role"}]
        for message in cases:
            with self.subTest(message=message):
                p, events, _ = self.invoke([raw_json_reply(message)] * 3, options=["--no-stream"])
                self.failed(p, events, retries=2)
                self.assertFalse(self.of_type(events, "assistant_message"))

    def test_stream_reasoning_only_is_not_empty_success_or_retried(self):
        reply = sse_reply([delta({"role": "assistant", "reasoning_content": "only reasoning"}),
                           delta({}, "stop"), "[DONE]"])
        p, events, _ = self.invoke([reply])
        self.failed(p, events)
        self.assertEqual("".join(e["text"] for e in self.of_type(events, "thinking_delta")), "only reasoning")
        self.assertFalse(self.of_type(events, "assistant_message"))

    def test_stream_wrong_role_is_not_overwritten(self):
        p, events, bodies = self.invoke([
            sse_reply([delta({"role": "user", "content": "wrong role"}), delta({}, "stop"), "[DONE]"]),
            sse_answer("correct role")])
        self.completed(p, events, "correct role")
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(len(self.of_type(events, "retry")), 1)
        self.assertEqual("".join(e["text"] for e in self.of_type(events, "content_delta")), "correct role")

    def test_jsonl_trusted_confirmation_resumes_without_reexecuting_uncertain_tool(self):
        call = tool_call("bash", {"command": "printf committed >> actual.txt; sleep 5"}, "effect")
        p, events, _ = self.invoke([json_reply("", calls=[call]), json_reply("confirmed without replay")],
            options=["--no-stream", "--shell", "--yes", "--tool-timeout", "1"],
            followups=[{"type": "reconcile", "confirmed": True, "tool_call_id": "effect",
                "content": "host observed committed file; process was stopped", "exit_code": 0}, {"type": "resume"}])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual([e["status"] for e in self.of_type(events, "cli_run_end")], ["blocked", "completed"])
        resolved = self.of_type(events, "cli_reconcile_end")[0]
        self.assertTrue(resolved["ok"] and resolved["resumable"])
        self.assertEqual(len(self.of_type(events, "tool_start")), 1)
        self.assertEqual((self.cwd / "actual.txt").read_text(), "committed")

    def test_expected_edit_error_returns_to_model_without_unknown_mutation(self):
        (self.cwd / "edit.txt").write_text("old exact text")
        bad = tool_call("replace", {"path": "edit.txt", "old_text": "not found", "new_text": "new"}, "bad")
        good = tool_call("replace", {"path": "edit.txt", "old_text": "old exact text", "new_text": "new exact text"}, "good")
        p, events, requests = self.invoke([json_reply("", calls=[bad]), json_reply("", calls=[good]), json_reply("fixed")],
            options=["--no-stream", "--tools", "workspace", "--yes"])
        self.assertEqual(p.returncode, 0, p.stderr)
        first, second = self.of_type(events, "tool_result")
        self.assertTrue(first["is_error"])
        self.assertFalse(first["execution_uncertain"])
        self.assertFalse(second["is_error"])
        self.assertTrue(json.loads(requests[1]["messages"][-1]["content"])["is_error"])
        self.assertEqual((self.cwd / "edit.txt").read_text(), "new exact text")

    def test_stop_is_accepted_as_terminal_for_complete_native_calls(self):
        call = tool_call("write", {"path": "terminal-stop.txt", "content": "confirmed complete parameters"})
        p, events, _ = self.invoke([json_reply("", calls=[call], finish="stop"), json_reply("done")],
            options=["--no-stream", "--tools", "workspace", "--yes"])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(self.of_type(events, "tool_result")), 1)
        self.assertEqual((self.cwd / "terminal-stop.txt").read_text(), "confirmed complete parameters")

    def test_nonstream_tools_require_nonempty_terminal_finish(self):
        call = tool_call("write", {"path": "missing-finish.txt", "content": "unsafe"})
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        for finish, omit in ((None, True), (None, False), ("", False)):
            with self.subTest(finish=finish, omit=omit):
                bad = raw_json_reply(message, finish=finish, omit_finish=omit)
                p, events, _ = self.invoke([bad] * 3, options=["--no-stream", "--tools", "workspace", "--yes"])
                self.failed(p, events, retries=2)
                self.assertFalse((self.cwd / "missing-finish.txt").exists())
                self.assertFalse(self.of_type(events, "assistant_message"))

    def test_stream_tool_without_finish_never_executes_or_retries(self):
        call = tool_call("write", {"path": "missing-stream-finish.txt", "content": "unsafe"})
        p, events, _ = self.invoke([sse_calls([call], finish=None)], options=["--tools", "workspace", "--yes"])
        self.failed(p, events)
        self.assertFalse((self.cwd / "missing-stream-finish.txt").exists())

    def test_jsonl_resume_partial_without_duplicate_user(self):
        p, events, requests = self.invoke([json_reply("first ", finish="length"), json_reply("second")],
            options=["--no-stream"], followups=[{"type": "resume"}])
        self.assertEqual(p.returncode, 0, p.stderr)
        ends = self.of_type(events, "cli_run_end")
        self.assertEqual([end["status"] for end in ends], ["partial", "completed"])
        self.assertTrue(ends[0]["resumable"])
        self.assertEqual(ends[1]["answer"], "first second")
        self.assertEqual(len(self.of_type(events, "user_message")), 1)
        self.assertEqual(sum(m.get("content") == "contract prompt" for m in requests[-1]["messages"]), 1)
        self.assertFalse(any("_runtime" in m for m in requests[-1]["messages"]))

    def test_jsonl_resume_model_failure_never_reexecutes_completed_tool(self):
        call = tool_call("write", {"path": "once.txt", "content": "actual completed write"})
        p, events, _ = self.invoke([json_reply("", calls=[call]), *[http_error(503, "busy")] * 3, json_reply("recovered")],
            options=["--no-stream", "--tools", "workspace", "--yes"], followups=[{"type": "resume"}])
        self.assertEqual(p.returncode, 0, p.stderr)
        ends = self.of_type(events, "cli_run_end")
        self.assertEqual([end["status"] for end in ends], ["failed", "completed"])
        self.assertTrue(ends[0]["resumable"])
        self.assertEqual(len(self.of_type(events, "tool_start")), 1)
        self.assertEqual((self.cwd / "once.txt").read_text(), "actual completed write")

    def test_actual_context_error_compacts_and_recovers_once(self):
        p, events, requests = self.invoke([json_reply("old answer"), http_error(400, "maximum context length exceeded"),
            json_reply("old facts summarized"), json_reply("new answer")], prompt="old facts " + "x" * 3000,
            options=["--no-stream"], followups=[{"type": "prompt", "text": "new question"}])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(len(self.of_type(events, "compact_end")), 1)
        self.assertEqual([e["status"] for e in self.of_type(events, "cli_run_end")], ["completed", "completed"])
        self.assertIn("x" * 3000, requests[2]["messages"][-1]["content"])
        self.assertEqual(sum(m.get("content") == "new question" for m in requests[-1]["messages"]), 1)
        self.assertEqual(sum(m["role"] == "system" for m in requests[-1]["messages"]), 1)

    def test_large_process_output_preserved_as_private_artifact(self):
        call = tool_call("bash", {"command": "head -c 100000 /dev/zero | tr '\\000' x"})
        target = self.root / "artifacts"
        p, events, requests = self.invoke([json_reply("", calls=[call]), json_reply("done")],
            options=["--no-stream", "--shell", "--yes", "--artifact-dir", str(target)])
        self.assertEqual(p.returncode, 0, p.stderr)
        result = self.of_type(events, "tool_result")[0]
        self.assertFalse(result["is_error"])
        self.assertTrue(result["truncated"])
        self.assertTrue(result["artifact_id"])
        saved = target / (result["artifact_id"] + ".artifact")
        self.assertEqual(saved.read_bytes(), b"x" * 100000)
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        envelope = json.loads(requests[1]["messages"][-1]["content"])
        self.assertEqual(envelope["artifact_id"], result["artifact_id"])
        self.assertLessEqual(len(envelope["content"].encode()), 65536)

    def test_output_limit_before_final_answer_is_partial_and_can_continue(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                first = (sse_reply([delta({"role": "assistant", "reasoning_content": "output budget exhausted while thinking"}),
                    delta({}, "length"), "[DONE]"]) if stream else json_reply("", finish="length"))
                p, events, _ = self.invoke([first, json_reply("actual final answer")],
                    options=[] if stream else ["--no-stream"], followups=[{"type": "resume"}])
                self.assertEqual(p.returncode, 0, p.stderr)
                partial, completed = self.of_type(events, "cli_run_end")
                self.assertEqual(partial["status"], "partial")
                self.assertEqual(partial["error_code"], "output_limit")
                self.assertTrue(partial["resumable"])
                self.assertEqual(completed["status"], "completed")
                self.assertEqual(completed["answer"], "actual final answer")
                self.assertFalse(self.of_type(events, "retry"))

    def test_length_text_is_partial_not_completed(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                reply = (sse_reply([delta({"role": "assistant", "content": "useful partial"}),
                                    delta({}, "length"), "[DONE]"]) if stream else
                         json_reply("useful partial", finish="length"))
                p, events, _ = self.invoke([reply], options=[] if stream else ["--no-stream"])
                self.assertEqual(p.returncode, 1, p.stderr)
                for name in ("run_end", "cli_run_end"):
                    end = self.of_type(events, name)[0]
                    self.assertEqual(end["status"], "partial")
                    self.assertEqual(end["answer"], "useful partial")
                self.assertFalse(self.of_type(events, "retry"))
                self.assertFalse(self.of_type(events, "tool_start"))

    def test_malformed_filtered_delta_is_never_protocol_retried(self):
        reply = sse_reply([{"choices": [{"index": 0, "finish_reason": "content_filter", "delta": []}]}, "[DONE]"])
        p, events, _ = self.invoke([reply])
        self.assertEqual(p.returncode, 2, p.stderr)
        end = self.of_type(events, "cli_run_end")[0]
        self.assertEqual(end["status"], "blocked")
        self.assertEqual(end["error_code"], "filtered")
        self.assertFalse(end["resumable"])
        self.assertFalse(self.of_type(events, "retry"))

    def test_content_filter_is_blocked_not_completed_or_retried(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                reply = (sse_reply([delta({}, "content_filter"), "[DONE]"])
                         if stream else json_reply("", finish="content_filter"))
                p, events, _ = self.invoke([reply], options=[] if stream else ["--no-stream"])
                self.assertEqual(p.returncode, 2, p.stderr)
                for name in ("run_end", "cli_run_end"):
                    self.assertEqual(self.of_type(events, name)[0]["status"], "blocked")
                self.assertFalse(self.of_type(events, "retry"))
                self.assertFalse(self.of_type(events, "tool_start"))

    def test_bad_tool_reply_then_correct_reply_does_not_execute_bad_intent(self):
        bad = raw_json_reply({"role": "assistant", "content": None, "tool_calls": [
            tool_call("write", {"path": "bad-intent.txt", "content": "unsafe"})]}, omit_finish=True)
        good_call = tool_call("write", {"path": "good-intent.txt", "content": "safe"}, "call_good")
        p, events, bodies = self.invoke([bad, json_reply(None, [good_call]), json_reply("recovered safely")],
                                        options=["--no-stream", "--tools", "workspace", "--yes"])
        self.completed(p, events, "recovered safely", 2, {k: 2 * v for k, v in USAGE.items()})
        self.assertEqual(bodies[0], bodies[1])
        self.assertFalse((self.cwd / "bad-intent.txt").exists())
        self.assertEqual((self.cwd / "good-intent.txt").read_text(), "safe")
        self.assertEqual(len(self.of_type(events, "retry")), 1)
        self.assertEqual(len(self.of_type(events, "tool_start")), 1)
        self.assertEqual(len(self.of_type(events, "tool_result")), 1)
        self.assertEqual(bodies[2]["messages"][-2]["tool_calls"], [good_call])

    def test_protocol_retry_after_tool_result_does_not_replay_side_effect(self):
        call = tool_call("bash", {"command": "printf 'one\\n' >> side-effect-count.txt"})
        p, events, bodies = self.invoke([json_reply(None, [call]), Reply(b"{bad json"), json_reply("done once")],
                                        options=["--no-stream", "--shell", "--yes"])
        self.completed(p, events, "done once", 2, {k: 2 * v for k, v in USAGE.items()})
        self.assertEqual((self.cwd / "side-effect-count.txt").read_text(), "one\n")
        self.assertEqual(bodies[1], bodies[2])
        self.assertEqual(len(self.of_type(events, "retry")), 1)
        self.assertEqual(len(self.of_type(events, "tool_start")), 1)
        self.assertEqual(len(self.of_type(events, "tool_result")), 1)
        self.assertEqual([m["role"] for m in bodies[2]["messages"][-2:]], ["assistant", "tool"])

    def test_invalid_arguments_never_execute_tool(self):
        cases = [('{"path":"forbidden.txt","content":', "parse error"),
                 ({"path": "forbidden.txt", "content": 42}, "unexpected JSON type")]
        for arguments, error in cases:
            with self.subTest(arguments=arguments):
                p, events, bodies = self.invoke([
                    sse_calls([tool_call("write", arguments)]), sse_answer("rejected safely")],
                    options=["--tools", "workspace", "--yes"])
                self.completed(p, events, "rejected safely", 2, {k: 2 * v for k, v in USAGE.items()})
                self.assertFalse((self.cwd / "forbidden.txt").exists())
                self.assertFalse(self.of_type(events, "tool_start"))
                self.assertFalse(self.of_type(events, "tool_update"))
                result = self.of_type(events, "tool_result")
                self.assertEqual(len(result), 1)
                self.assertIs(result[0]["is_error"], True)
                self.assertEqual(result[0]["exit_code"], 1)
                self.assertIn(error, result[0]["content"])
                model_result = bodies[1]["messages"][-1]
                self.assertEqual((model_result["role"], model_result["tool_call_id"], model_result["name"]),
                                 ("tool", "call_test", "write"))
                envelope = json.loads(model_result["content"])
                self.assertEqual(envelope["content"], result[0]["content"])
                self.assertIs(envelope["is_error"], True)
                self.assertEqual(envelope["exit_code"], 1)

    def test_length_finish_refuses_even_valid_tool_arguments(self):
        call = tool_call("write", {"path": "truncated.txt", "content": "must not be written"})
        for stream in (False, True):
            with self.subTest(stream=stream):
                reply = sse_calls([call], finish="length") if stream else json_reply(None, [call], finish="length")
                p, events, _ = self.invoke([reply], options=["--tools", "workspace", "--yes"] +
                                            ([] if stream else ["--no-stream"]))
                self.assertEqual(p.returncode, 2, p.stderr)
                for name in ("run_end", "cli_run_end"):
                    self.assertEqual(self.of_type(events, name)[0]["status"], "blocked")
                self.assertFalse((self.cwd / "truncated.txt").exists())
                self.assertFalse(self.of_type(events, "tool_start"))
                self.assertFalse(self.of_type(events, "tool_update"))
                self.assertFalse(self.of_type(events, "retry"))

    def test_plain_tool_call_markup_is_only_text(self):
        text = '<tool_call>{"name":"write","arguments":{"path":"markup.txt","content":"unsafe"}}</tool_call>'
        p, events, _ = self.invoke([sse_answer(text)], options=["--tools", "workspace", "--yes"])
        self.completed(p, events, text)
        self.assertFalse(self.of_type(events, "tool_start"))
        self.assertFalse(self.of_type(events, "tool_result"))
        self.assertFalse((self.cwd / "markup.txt").exists())

    def test_minimal_example_single_model_call_no_tools_or_session(self):
        p, _, bodies = self.invoke([json_reply("minimal 中文")], binary="minimal-chat", prompt="hello minimal")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), "minimal 中文")
        self.assertNotIn("tools", bodies[0])
        self.assertIs(bodies[0]["stream"], False)
        self.assertNotIn("stream_options", bodies[0])
        self.assertEqual(bodies[0]["messages"], [{"role": "user", "content": "hello minimal"}])
        self.assertFalse(Path(self.traces[-1]["AI_BASE_HOME"]).exists())

    def test_custom_add_example_roundtrip_42_no_core_changes(self):
        call = tool_call("add", {"a": 19, "b": 23}, "call_add")
        p, _, bodies = self.invoke([json_reply(None, [call]), json_reply("42")], binary="custom-tool")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), "42")
        self.assertEqual({t["function"]["name"] for t in bodies[0]["tools"]}, {"add"})
        schema = bodies[0]["tools"][0]["function"]["parameters"]
        self.assertEqual(set(schema["required"]), {"a", "b"})
        self.assertIs(schema["additionalProperties"], False)
        self.assertEqual(schema["properties"]["a"]["type"], "integer")
        self.assertEqual(bodies[1]["tools"], bodies[0]["tools"])
        self.assertEqual(bodies[1]["messages"][-2]["tool_calls"], [call])
        result = bodies[1]["messages"][-1]
        self.assertEqual((result["role"], result["name"], result["tool_call_id"]), ("tool", "add", "call_add"))
        self.assertEqual(json.loads(result["content"]), {"sum": 42})
        self.assertFalse(Path(self.traces[-1]["AI_BASE_HOME"]).exists())

    def test_ic_example_outline_roundtrip_and_schemas_are_example_only(self):
        (self.cwd / "counter.sv").write_text("module smoke_counter(input logic clk);\nendmodule\n", encoding="utf-8")
        call = tool_call("hdl_outline", {"path": "counter.sv"}, "call_hdl")
        p, _, bodies = self.invoke([json_reply(None, [call]), json_reply("observed smoke_counter")], binary="ic-agent")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout), "observed smoke_counter")
        definitions = {t["function"]["name"]: t["function"]["parameters"] for t in bodies[0]["tools"]}
        self.assertTrue(IC_NAMES <= set(definitions))
        self.assertEqual(definitions["hdl_outline"]["required"], ["path"])
        self.assertEqual(definitions["hdl_outline"]["properties"]["path"], {"type": "string"})
        for name in IC_NAMES:
            self.assertEqual(definitions[name]["type"], "object")
            self.assertIs(definitions[name]["additionalProperties"], False)
        self.assertEqual(bodies[1]["messages"][-2]["tool_calls"], [call])
        self.assertEqual(bodies[1]["messages"][-1], {"role": "tool", "tool_call_id": "call_hdl",
                         "name": "hdl_outline", "content": "1: module smoke_counter\n"})
        self.assertEqual(bodies[1]["tools"], bodies[0]["tools"])
        self.assertFalse(Path(self.traces[-1]["AI_BASE_HOME"]).exists())
        # Exercise the generic CLI *after* the example, explicitly with extensions.
        for tools in ("read-only", "workspace"):
            p, events, bodies = self.invoke([sse_answer("generic")], options=["--tools", tools])
            self.completed(p, events, "generic")
            names = {t["function"]["name"] for t in bodies[0]["tools"]}
            self.assertTrue({"read", "list", "grep", "ask"} <= names)
            self.assertFalse(IC_NAMES & names)
            self.assertNotIn("add", names)


def main():
    global BIN_DIR, DEADLINE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin-dir", type=Path, default=BIN_DIR, help="existing static binaries (default: ./bin)")
    args, unittest_args = parser.parse_known_args()
    BIN_DIR = args.bin_dir.expanduser().resolve()
    for binary in ("ai-base", "minimal-chat", "custom-tool", "ic-agent"):
        path = BIN_DIR / binary
        if not path.is_file() or not os.access(path, os.X_OK):
            parser.error(f"missing executable: {path}; build separately before running this test")
    DEADLINE = time.monotonic() + 180
    unittest.main(argv=[sys.argv[0], *unittest_args], verbosity=2)


if __name__ == "__main__":
    main()
