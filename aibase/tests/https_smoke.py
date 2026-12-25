#!/usr/bin/env python3
"""Offline HTTPS adapter/CLI/example contracts; no installations or public network.

python3 tests/https_smoke.py --bin-dir ./bin
python3 tests/https_smoke.py --self-test  # PKI/server checks before adapter rebuild

Python standard library + existing openssl executable only. All private keys,
certificates, sessions and copied binaries live in TemporaryDirectory. Servers
bind only 127.0.0.1 with OS-assigned ports. No production/build files are changed.
The isolated binary test proves private-CA rejection and explicit-CA success,
NOT successful authentication against a real Mozilla-trusted public endpoint.
"""
import argparse
import http.client
import http.server
import json
import os
from pathlib import Path
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "bin"
KEY = "fake-https-key-never-real"
DEADLINE = None


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def openssl(directory, *args, success=True):
    result = subprocess.run(["openssl", *map(str, args)], cwd=directory,
                            capture_output=True, text=True, timeout=15)
    if success and result.returncode:
        raise RuntimeError(f"openssl {args[0]} failed: {result.stderr}")
    return result


class PKI:
    """Two private roots; IP/DNS SAN, wrong SAN and deterministically expired leaf."""
    def __init__(self, root):
        self.root = root
        for name in ("trusted", "other"):
            openssl(root, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
                    "-days", "2", "-subj", f"/CN=AI Base {name} temporary CA",
                    "-addext", "basicConstraints=critical,CA:TRUE",
                    "-addext", "keyUsage=critical,keyCertSign,cRLSign",
                    "-keyout", f"{name}.key", "-out", f"{name}.pem")
        openssl(root, "req", "-new", "-newkey", "rsa:2048", "-nodes", "-sha256",
                "-subj", "/CN=localhost", "-keyout", "server.key", "-out", "server.csr")
        for name, ca, san in (("valid", "trusted", "DNS:localhost,IP:127.0.0.1"),
                              ("wrong", "trusted", "DNS:wrong.invalid"),
                              ("untrusted", "other", "DNS:localhost,IP:127.0.0.1")):
            ext = root / f"{name}.ext"
            ext.write_text("basicConstraints=critical,CA:FALSE\n"
                           "keyUsage=critical,digitalSignature,keyEncipherment\n"
                           f"extendedKeyUsage=serverAuth\nsubjectAltName={san}\n")
            openssl(root, "x509", "-req", "-in", "server.csr", "-CA", f"{ca}.pem",
                    "-CAkey", f"{ca}.key", "-set_serial", str({"valid": 2, "wrong": 3,
                    "untrusted": 4}[name]), "-days", "2", "-sha256", "-extfile", ext,
                    "-out", f"{name}.pem")
        (root / "index").write_text("")
        (root / "serial").write_text("10\n")
        (root / "newcerts").mkdir()
        # Relative paths resolve in the private openssl cwd; no project key files.
        (root / "ca.cnf").write_text("""[ca]
default_ca=local
[local]
database=index
serial=serial
new_certs_dir=newcerts
certificate=trusted.pem
private_key=trusted.key
default_md=sha256
default_days=2
policy=policy
x509_extensions=server_ext
[policy]
commonName=supplied
[server_ext]
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,IP:127.0.0.1
""")
        openssl(root, "ca", "-batch", "-notext", "-config", "ca.cnf", "-in", "server.csr",
                "-startdate", "20000101000000Z", "-enddate", "20000102000000Z",
                "-out", "expired.pem")
        for key in root.glob("*.key"):
            key.chmod(0o600)
        self.ca = root / "trusted.pem"
        self.other_ca = root / "other.pem"
        self.empty = root / "empty.pem"
        self.empty.write_bytes(b"")
        self.bad = root / "bad.pem"
        self.bad.write_text("-----BEGIN CERTIFICATE-----\nnot-base64!\n-----END CERTIFICATE-----\n")
        self.missing = root / "missing.pem"

    def context(self, name):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(self.root / f"{name}.pem", self.root / "server.key")
        return context


def call(name, arguments):
    return {"id": "call_https", "type": "function", "function": {
        "name": name, "arguments": encode(arguments)}}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def respond(self):
        record = {"method": self.command, "path": self.path, "headers": dict(self.headers)}
        with self.server.lock:
            index = len(self.server.requests)
            self.server.requests.append(record)
        # Record headers BEFORE reading the body: leaks still count on partial POST.
        raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        record["body"] = json.loads(raw) if raw else None
        if index >= len(self.server.plan):
            self.send_error(400, "unexpected fake request")
            return
        reply = self.server.plan[index]
        if "redirect" in reply:
            self.send_response(302)
            self.send_header("Location", reply["redirect"])
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return
        body = record["body"] or {}
        stream = body.get("stream", False)
        tool = reply.get("tool")
        message = {"role": "assistant", "content": None if tool else reply.get("answer", "HTTPS 中文")}
        if tool:
            message["tool_calls"] = [tool]
        finish = "tool_calls" if tool else "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
        self.send_header("Connection", "close")
        if stream:
            delta = dict(message)
            if tool:
                delta["tool_calls"] = [dict(tool, index=0)]
            events = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            wire = ("".join("data: " + encode(e) + "\r\n\r\n" for e in events)
                    + "data: [DONE]\r\n\r\n").encode()
            self.send_header("Transfer-Encoding", "chunked")
        else:
            wire = encode({"choices": [{"index": 0, "message": message,
                                        "finish_reason": finish}]}).encode()
            self.send_header("Content-Length", str(len(wire)))
        self.end_headers()
        self.close_connection = True
        try:
            if reply.get("stall"):
                # A real TLS/SSE read wait after a valid response header/delta.
                fragment = b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                self.wfile.write(f"{len(fragment):x}\r\n".encode() + fragment + b"\r\n")
                self.wfile.flush()
                self.server.waiting.set()
                self.server.release.wait(10)
                return
            if stream:
                # Split SSE prefixes, JSON and Chinese UTF-8 across HTTP chunks.
                offset = 0
                for size in (1, 2, 7, 3, 19) * (len(wire) // 32 + 2):
                    part = wire[offset:offset + size]
                    if not part:
                        break
                    self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                    offset += len(part)
                self.wfile.write(b"0\r\n\r\n")
            else:
                self.wfile.write(wire)
            self.wfile.flush()
        except (OSError, ssl.SSLError):
            record["client_closed"] = True

    do_POST = respond
    do_GET = respond


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, context=None, plan=(), handshake_stall=False):
        super().__init__(("127.0.0.1", 0), Handler)
        self.context = context
        self.plan = list(plan)
        self.handshake_stall = handshake_stall
        self.lock = threading.Lock()
        self.requests = []
        self.connections = []
        self.errors = []
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.thread = threading.Thread(target=self.serve_forever,
                                       kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def process_request_thread(self, request, address):
        connection = {"peer": address[0], "tls": bool(self.context)}
        with self.lock:
            self.connections.append(connection)
        request.settimeout(8)
        try:
            if self.handshake_stall:
                # Consume only ClientHello, then deliberately never complete TLS.
                connection["hello"] = request.recv(8192).hex()
                self.waiting.set()
                self.release.wait(10)
                return
            if self.context:
                request = self.context.wrap_socket(request, server_side=True)
                connection["handshake_ok"] = True
                connection["version"] = request.version()
            self.finish_request(request, address)
        except (OSError, ssl.SSLError) as error:
            connection["error"] = str(error)
        except Exception as error:
            self.errors.append(repr(error))
        finally:
            self.shutdown_request(request)

    def url(self, host="127.0.0.1"):
        scheme = "https" if self.context else "http"
        return f"{scheme}://{host}:{self.server_port}/v1"

    def close(self):
        self.release.set()
        self.shutdown()
        self.server_close()
        self.thread.join(timeout=2)


def server_self_test(pki):
    """Verify generated cert properties AND Python's real TLS/HTTP handshake path."""
    openssl(pki.root, "verify", "-CAfile", pki.ca, "-verify_ip", "127.0.0.1", "valid.pem")
    for name, why in (("wrong", "IP address mismatch"), ("expired", "certificate has expired"),
                      ("untrusted", "unable to get local issuer certificate")):
        result = openssl(pki.root, "verify", "-CAfile", pki.ca, "-verify_ip", "127.0.0.1",
                         f"{name}.pem", success=False)
        if not result.returncode or why not in result.stdout + result.stderr:
            raise AssertionError(f"invalid {name} certificate fixture: {result.stdout}{result.stderr}")
    trusted = ssl.create_default_context(cafile=str(pki.ca))
    for name in ("valid", "wrong", "expired", "untrusted"):
        server = Server(pki.context(name), [{"answer": "fixture verified"},
                                           {"answer": "SSE fixture 中文"}])
        try:
            contexts = [trusted, ssl.create_default_context()] if name == "valid" else [trusted]
            for context in contexts:
                client = http.client.HTTPSConnection("127.0.0.1", server.server_port,
                                                    context=context, timeout=3)
                try:
                    client.request("POST", "/v1/chat/completions", encode({"stream": False}),
                                   {"Content-Type": "application/json"})
                    response = client.getresponse()
                    if name != "valid" or context is not trusted:
                        raise AssertionError("invalid/untrusted certificate accepted by fixture check")
                    assert response.status == 200
                    assert json.loads(response.read())["choices"][0]["message"]["content"] == "fixture verified"
                except ssl.SSLCertVerificationError:
                    if name == "valid" and context is trusted:
                        raise
                finally:
                    client.close()
            if name == "valid":
                client = http.client.HTTPSConnection("127.0.0.1", server.server_port,
                                                    context=trusted, timeout=3)
                try:
                    client.request("POST", "/v1/chat/completions", encode({"stream": True}),
                                   {"Content-Type": "application/json"})
                    response = client.getresponse()
                    wire = response.read().decode()
                    assert response.status == 200
                    assert "SSE fixture 中文" in wire and wire.endswith("data: [DONE]\r\n\r\n")
                finally:
                    client.close()
            assert len(server.requests) == (2 if name == "valid" else 0), server.requests
            assert not server.errors, server.errors
        finally:
            server.close()


class HTTPSSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cert_temp = tempfile.TemporaryDirectory(prefix="ai-base-https-pki-")
        cls.addClassCleanup(cls.cert_temp.cleanup)
        cls.pki = PKI(Path(cls.cert_temp.name))
        server_self_test(cls.pki)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ai-base-https-smoke-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cwd = self.root / "workspace"
        self.cwd.mkdir()
        self.home = self.root / "home"
        self.home.mkdir()
        self.servers = []
        self.traces = []
        self.invocations = 0
        self.env = dict(os.environ, HOME=str(self.home), AI_BASE_MODEL="fake-https",
                        AI_BASE_API_KEY=KEY)
        for name in list(self.env):
            if name.lower().endswith("_proxy") or name in (
                    "AI_BASE_CA_FILE", "AI_BASE_URL", "AI_BASE_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR"):
                self.env.pop(name)
        for name in ("CONFIG", "DATA", "CACHE", "STATE"):
            self.env[f"XDG_{name}_HOME"] = str(self.root / name.lower())

    def tearDown(self):
        result = self._outcome.result
        if any(test is self or getattr(test, "test_case", None) is self
               for test, _ in result.failures + result.errors):
            evidence = {"invocations": self.traces, "servers": [
                {"url": s.url(), "requests": s.requests, "connections": s.connections,
                 "errors": s.errors} for s in self.servers]}
            print("\nLOCAL HTTPS EVIDENCE " + self.id() + "\n" +
                  json.dumps(evidence, ensure_ascii=False, indent=2), file=sys.stderr)

    def server(self, name="valid", plan=(), tls=True, stall=False):
        server = Server(self.pki.context(name) if tls else None, plan, stall)
        self.servers.append(server)
        self.addCleanup(server.close)
        return server

    def invoke(self, server, options=(), ca=None, binary="ai-base", executable=None,
               host="127.0.0.1", cancel=False):
        self.invocations += 1
        storage = self.root / f"private-{self.invocations}"
        env = dict(self.env, AI_BASE_URL=server.url(host), AI_BASE_HOME=str(storage))
        if ca is not None:
            env["AI_BASE_CA_FILE"] = str(ca)
        argv = [str(executable or BIN_DIR / binary)]
        if binary == "ai-base":
            argv += ["--cwd", str(self.cwd), "--jsonl", "--max-steps", "4", *options]
            stdin = encode({"type": "prompt", "text": "HTTPS contract"}) + "\n"
        else:
            argv += ["HTTPS contract"]
            if binary == "ic-agent":
                argv.append(str(self.cwd))
            stdin = ""
        trace = {"argv": argv, "url": env["AI_BASE_URL"], "ca": env.get("AI_BASE_CA_FILE")}
        self.traces.append(trace)
        budget = min(12, DEADLINE - time.monotonic()) if DEADLINE else 12
        self.assertGreater(budget, 0, "HTTPS suite exceeded 180-second budget")
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, cwd=self.cwd, env=env)
        try:
            if cancel:
                process.stdin.write(stdin)
                process.stdin.flush()
                self.assertTrue(server.waiting.wait(min(5, budget)), "did not reach blocked TLS/SSE")
                self.assertIsNone(process.poll(), "process exited before cancellation")
                start = time.monotonic()
                process.send_signal(signal.SIGINT)
                stdout, stderr = process.communicate(timeout=3)
                trace["cancel_seconds"] = time.monotonic() - start
            else:
                stdout, stderr = process.communicate(stdin, timeout=budget)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=3)
        trace.update(returncode=process.returncode, stdout=stdout, stderr=stderr)
        events = [json.loads(line) for line in stdout.splitlines()] if binary == "ai-base" else []
        self.assertFalse(server.errors, server.errors)
        # Config/credentials must not enter persisted session files.
        if storage.exists():
            for path in storage.rglob("*"):
                if path.is_file():
                    text = path.read_bytes()
                    self.assertNotIn(KEY.encode(), text, f"key persisted in {path}")
                    self.assertNotIn(b"-----BEGIN CERTIFICATE-----", text, f"CA persisted in {path}")
                    self.assertNotIn(b"-----BEGIN PRIVATE KEY-----", text, f"key persisted in {path}")
        return process.returncode, events, stdout, stderr

    def completed(self, result, answer="HTTPS 中文"):
        code, events, stdout, stderr = result
        self.assertEqual(code, 0, stderr + stdout)
        ends = [e for e in events if e.get("type") == "cli_run_end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual((ends[0]["status"], ends[0]["answer"]), ("completed", answer))
        return events

    def rejected(self, result, server):
        code, events, stdout, stderr = result
        self.assertEqual(code, 2, stderr + stdout)
        ends = [e for e in events if e.get("type") == "cli_run_end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["status"], "failed")
        self.assertTrue(ends[0]["error"], stdout)
        self.assertEqual(server.requests, [], "invalid TLS/CA server received HTTP/API key")
        self.assertFalse([e for e in events if e.get("type") == "tool_start"])
        return ends[0]["error"]

    def trusted_requests(self, server, count):
        self.assertEqual(len(server.requests), count, server.requests)
        for request in server.requests:
            self.assertEqual(request["method"], "POST")
            self.assertEqual(request["path"], "/v1/chat/completions")
            self.assertEqual(request["headers"].get("Authorization"), "Bearer " + KEY)
            self.assertEqual(request["body"]["model"], "fake-https")
        return [r["body"] for r in server.requests]

    def test_default_private_ca_rejected_before_authorization(self):
        server = self.server(plan=[{}])
        self.rejected(self.invoke(server, options=["--no-stream"]), server)
        self.assertTrue(server.connections, "must actually attempt TLS, not just reject https scheme")

    def test_explicit_ca_nonstream_ip_and_dns_san(self):
        for host in ("127.0.0.1", "localhost"):
            with self.subTest(host=host):
                server = self.server(plan=[{}])
                self.completed(self.invoke(server, options=["--no-stream", "--ca-file", str(self.pki.ca)], host=host))
                bodies = self.trusted_requests(server, 1)
                self.assertIs(bodies[0]["stream"], False)

    def test_forced_tls12_and_tls13(self):
        for version, expected in ((ssl.TLSVersion.TLSv1_2, "TLSv1.2"),
                                  (ssl.TLSVersion.TLSv1_3, "TLSv1.3")):
            with self.subTest(version=expected):
                server = self.server(plan=[{}])
                server.context.minimum_version = version
                server.context.maximum_version = version
                self.completed(self.invoke(server, ca=self.pki.ca))
                self.trusted_requests(server, 1)
                self.assertEqual(server.connections[0]["version"], expected)

    def test_ecdsa_server_certificate_and_dns_sni(self):
        root = self.pki.root
        openssl(root, "req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                "-nodes", "-sha256", "-subj", "/CN=localhost", "-keyout", "ec-server.key", "-out", "ec-server.csr")
        openssl(root, "x509", "-req", "-in", "ec-server.csr", "-CA", "trusted.pem", "-CAkey", "trusted.key",
                "-set_serial", "19", "-days", "2", "-sha256", "-extfile", "valid.ext", "-out", "ec-server.pem")
        (root / "ec-server.key").chmod(0o600)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(root / "ec-server.pem", root / "ec-server.key")
        names = []
        context.set_servername_callback(lambda _socket, name, _context: names.append(name))
        server = self.server(plan=[{}])
        server.context = context
        self.completed(self.invoke(server, ca=self.pki.ca, host="localhost"))
        self.trusted_requests(server, 1)
        self.assertEqual(names, ["localhost"])

    def test_system_ca_environment_cannot_override_embedded_trust(self):
        self.env["SSL_CERT_FILE"] = str(self.pki.ca)
        self.env["SSL_CERT_DIR"] = str(self.pki.root)
        self.env["OPENSSL_CONF"] = str(self.pki.root / "ca.cnf")
        server = self.server(plan=[{}])
        self.rejected(self.invoke(server), server)

    def test_sse_tool_roundtrip_verified_by_real_tool_output(self):
        (self.cwd / "evidence.txt").write_text("TLS tool evidence\n")
        tool = call("read", {"path": "evidence.txt"})
        server = self.server(plan=[{"tool": tool}, {"answer": "tool HTTPS complete"}])
        events = self.completed(self.invoke(server, ca=self.pki.ca,
                                           options=["--tools", "read-only"]), "tool HTTPS complete")
        bodies = self.trusted_requests(server, 2)
        self.assertTrue(all(b["stream"] is True for b in bodies))
        tool_result = bodies[1]["messages"][-1]
        self.assertEqual((tool_result["role"], tool_result["name"], tool_result["tool_call_id"]),
                         ("tool", "read", "call_https"))
        self.assertEqual(tool_result["content"], "1: TLS tool evidence\n")
        self.assertTrue([e for e in events if e.get("type") == "content_delta"])
        self.assertTrue([e for e in events if e.get("type") == "tool_result" and not e["is_error"]])

    def test_env_ca_and_cli_override_replace_environment(self):
        server = self.server(plan=[{}])
        self.completed(self.invoke(server, ca=self.pki.ca))
        self.trusted_requests(server, 1)
        server = self.server(plan=[{}])
        self.completed(self.invoke(server, ca=self.pki.missing,
                                   options=["--ca-file", str(self.pki.ca)]))
        self.trusted_requests(server, 1)
        server = self.server(plan=[{}])
        self.rejected(self.invoke(server, ca=self.pki.ca,
                                 options=["--ca-file", str(self.pki.other_ca)]), server)
        server = self.server("untrusted", plan=[{}])
        self.completed(self.invoke(server, ca=self.pki.ca,
                                   options=["--ca-file", str(self.pki.other_ca)]))
        self.trusted_requests(server, 1)
        # Explicit empty PATH overrides the otherwise valid env CA, selecting public roots.
        server = self.server(plan=[{}])
        self.rejected(self.invoke(server, ca=self.pki.ca, options=["--ca-file", ""]), server)

    def test_wrong_san_expired_and_untrusted_ca_never_receive_key(self):
        for name in ("wrong", "expired", "untrusted"):
            with self.subTest(certificate=name):
                server = self.server(name, plan=[{}])
                self.rejected(self.invoke(server, ca=self.pki.ca), server)
                self.assertTrue(server.connections, "validation must be exercised by TLS connection")

    def test_invalid_explicit_ca_is_error_without_public_root_fallback(self):
        for path in (self.pki.bad, self.pki.empty, self.pki.missing):
            for source in ("env", "cli"):
                with self.subTest(path=path.name, source=source):
                    server = self.server(plan=[{}])
                    options = ["--ca-file", str(path)] if source == "cli" else []
                    error = self.rejected(self.invoke(server, ca=path if source == "env" else self.pki.ca,
                                                      options=options), server)
                    # Must identify local CA loading/format failure rather than silently
                    # falling back to roots and reporting generic peer-chain failure.
                    self.assertRegex(error.lower(), r"ca (?:file|pem|certificate|bundle)|ca[-_]file|pem|trust (?:store|roots)")

    def test_ca_value_named_jsonl_is_not_output_mode(self):
        env = dict(self.env, AI_BASE_HOME=str(self.root / "parse-only"))
        for flag, text in (("--version", "ai-base 0.3.0\n"), ("--help", "ai-base —")):
            result = subprocess.run([str(BIN_DIR / "ai-base"), "--ca-file", "--jsonl", flag],
                                    cwd=self.cwd, env=env, capture_output=True, text=True, timeout=3)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(result.stdout.startswith(text), result.stdout)
            self.assertFalse(result.stdout.startswith("{"), "CA value incorrectly selected JSONL")
        result = subprocess.run([str(BIN_DIR / "ai-base"), "--ca-file", "--jsonl", "--jsonl", "--version"],
                                cwd=self.cwd, env=env, capture_output=True, text=True, timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), {"type": "version", "version": "0.3.0"})

    def test_redirect_https_to_http_and_https_does_not_forward_bearer(self):
        for tls in (False, True):
            with self.subTest(target="https" if tls else "http"):
                target = self.server(plan=[{}], tls=tls)
                origin = self.server(plan=[{"redirect": target.url() + "/capture"}])
                code, events, stdout, stderr = self.invoke(origin, ca=self.pki.ca)
                self.assertEqual(code, 2, stderr + stdout)
                ends = [e for e in events if e.get("type") == "cli_run_end"]
                self.assertEqual(len(ends), 1)
                self.assertEqual(ends[0]["status"], "failed")
                self.assertIn("302", ends[0]["error"])
                self.trusted_requests(origin, 1)
                self.assertEqual(target.requests, [], "redirect target received request/Bearer")
                self.assertEqual(target.connections, [], "redirect target was contacted")

    def test_sigint_cancels_blocked_tls_handshake_and_sse(self):
        for phase in ("handshake", "sse"):
            with self.subTest(phase=phase):
                server = self.server(plan=[{"stall": True}], stall=phase == "handshake")
                code, events, stdout, stderr = self.invoke(server, ca=self.pki.ca, cancel=True)
                self.assertEqual(code, 130, stderr + stdout)
                ends = [e for e in events if e.get("type") == "cli_run_end"]
                self.assertEqual(len(ends), 1)
                self.assertEqual(ends[0]["status"], "cancelled")
                if phase == "handshake":
                    self.assertEqual(server.requests, [])
                    self.assertNotIn(KEY.encode().hex(), encode(server.connections))
                else:
                    self.trusted_requests(server, 1)

    def test_binary_alone_needs_no_ca_sidecar(self):
        directory = self.root / "binary-alone"
        directory.mkdir()
        copied = directory / "ai-base"
        shutil.copy2(BIN_DIR / "ai-base", copied)
        self.assertEqual(list(directory.iterdir()), [copied])
        server = self.server(plan=[{}])
        self.rejected(self.invoke(server, executable=copied), server)
        self.assertTrue(server.connections, "isolated binary must have a working TLS implementation")
        server = self.server(plan=[{}])
        self.completed(self.invoke(server, executable=copied, ca=self.pki.ca))
        self.trusted_requests(server, 1)
        self.assertEqual(list(directory.iterdir()), [copied])

    def test_three_examples_https_api_and_tool_results(self):
        (self.cwd / "counter.sv").write_text("module https_counter(input logic clk);\nendmodule\n")
        for binary, tool, answer in (
                ("minimal-chat", None, "minimal HTTPS"),
                ("custom-tool", call("add", {"a": 19, "b": 23}), "42"),
                ("ic-agent", call("hdl_outline", {"path": "counter.sv"}), "https_counter")):
            with self.subTest(binary=binary):
                plan = [{"tool": tool}, {"answer": answer}] if tool else [{"answer": answer}]
                server = self.server(plan=plan)
                code, _, stdout, stderr = self.invoke(server, ca=self.pki.ca, binary=binary)
                self.assertEqual(code, 0, stderr + stdout)
                self.assertEqual(json.loads(stdout), answer)
                bodies = self.trusted_requests(server, len(plan))
                self.assertTrue(all(b["stream"] is False for b in bodies))
                if binary == "minimal-chat":
                    self.assertNotIn("tools", bodies[0])
                else:
                    result = bodies[1]["messages"][-1]
                    self.assertEqual((result["role"], result["tool_call_id"]), ("tool", "call_https"))
                    if binary == "custom-tool":
                        self.assertEqual(json.loads(result["content"]), {"sum": 42})
                    else:
                        self.assertEqual(result["content"], "1: module https_counter\n")
                # Examples must also fail closed if their environment CA is wrong.
                invalid = self.server(plan=[{}])
                code, _, stdout, stderr = self.invoke(invalid, ca=self.pki.other_ca, binary=binary)
                self.assertEqual(code, 2, stderr + stdout)
                self.assertEqual(invalid.requests, [], "example sent key to an untrusted server")

    def invoke_sdk(self, server, mode):
        """No CLI signal policy: execute the independent direct-OpenAIModel helper."""
        helper = BIN_DIR / "tls-transport-test"
        self.assertTrue(helper.is_file() and os.access(helper, os.X_OK),
                        f"missing executable: {helper}; build SDK helper separately")
        argv = [str(helper), server.url(), str(self.pki.ca), mode]
        trace = {"argv": argv, "url": server.url(), "ca": str(self.pki.ca), "mode": mode}
        self.traces.append(trace)
        self.invocations += 1
        budget = min(5, DEADLINE - time.monotonic()) if DEADLINE else 5
        self.assertGreater(budget, 0, "HTTPS suite exceeded 180-second budget")
        start = time.monotonic()
        result = subprocess.run(argv, cwd=self.cwd, env=self.env, capture_output=True,
                                text=True, timeout=budget)
        trace.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                     elapsed_seconds=time.monotonic() - start)
        self.assertFalse(server.errors, server.errors)
        return result, trace["elapsed_seconds"]

    def test_sdk_sigpipe_guard_restores_default_policy_after_event_cancellation(self):
        server = self.server(plan=[{}])
        result, _ = self.invoke_sdk(server, "signal")
        evidence = result.stderr + result.stdout
        self.assertIn("SIGPIPE_GUARD_OK\n", result.stdout, evidence)
        self.assertEqual(result.returncode, -signal.SIGPIPE, evidence)
        bodies = self.trusted_requests(server, 1)
        self.assertIs(bodies[0]["stream"], True)
        self.assertTrue(server.connections[0].get("handshake_ok"), server.connections)

    def test_sdk_large_payload_cancellation_during_stalled_tls_handshake(self):
        server = self.server(plan=[{}], stall=True)
        result, elapsed = self.invoke_sdk(server, "cancel")
        evidence = result.stderr + result.stdout
        self.assertEqual(result.returncode, 0, evidence)
        self.assertIn("SDK_CANCELLED\n", result.stdout, evidence)
        self.assertLess(elapsed, 3, "SDK cancellation did not promptly unwind TLS")
        self.assertTrue(server.waiting.is_set(), "SDK did not reach blocked TLS handshake")
        self.assertTrue(server.connections and server.connections[0].get("hello"),
                        "fake TLS server never received ClientHello")
        self.assertEqual(server.requests, [], "handshake cancellation sent a POST/API key")
        self.assertNotIn(KEY.encode().hex(), encode(server.connections))

    def test_sdk_nonstream_success_restores_signal_state(self):
        server = self.server(plan=[{}])
        result, _ = self.invoke_sdk(server, "normal")
        evidence = result.stderr + result.stdout
        self.assertEqual(result.returncode, 0, evidence)
        self.assertIn("SDK_NORMAL_OK\n", result.stdout, evidence)
        bodies = self.trusted_requests(server, 1)
        self.assertIs(bodies[0]["stream"], False)


def main():
    global BIN_DIR, DEADLINE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin-dir", type=Path, default=BIN_DIR, help="existing binaries; build separately")
    parser.add_argument("--self-test", action="store_true", help="only check PKI and fake TLS servers")
    args, unittest_args = parser.parse_known_args()
    if not shutil.which("openssl"):
        parser.error("openssl executable is required; this test never installs packages")
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="ai-base-https-self-test-") as directory:
            server_self_test(PKI(Path(directory)))
        print("HTTPS PKI/server self-test passed (no product binaries invoked)")
        return
    BIN_DIR = args.bin_dir.expanduser().resolve()
    for binary in ("ai-base", "minimal-chat", "custom-tool", "ic-agent", "tls-transport-test"):
        if not (BIN_DIR / binary).is_file() or not os.access(BIN_DIR / binary, os.X_OK):
            parser.error(f"missing executable: {BIN_DIR / binary}; build separately")
    DEADLINE = time.monotonic() + 180
    unittest.main(argv=[sys.argv[0], *unittest_args], verbosity=2)


if __name__ == "__main__":
    main()
