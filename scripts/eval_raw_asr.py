#!/usr/bin/env python3
"""Offline-first raw ASR evaluation. Never records, loads, or unloads a model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "loud_dictation"))
sys.path.insert(0, str(ROOT))
from dictation_polish import DEFAULT_PREFS, build_asr_context, select_terms

SAMPLE_RATE = 16000
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af]")
MIXED = re.compile(HAN.pattern + r"|[a-z0-9]+(?:[._+/-][a-z0-9]+)*|[^\W\d_]", re.IGNORECASE)
VARIANTS = ("no_context", "current", "domain", "segmented_no_context",
            "segmented_current", "segmented_full_context")


def normalized(text):
    return unicodedata.normalize("NFKC", text).casefold()


def tokens(text):
    return MIXED.findall(normalized(text))


def distance(a, b):
    """Levenshtein edit count; works for either chars or tokens."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def term_count(text, term):
    term = normalized(term)
    pattern = re.escape(term)
    if re.match(r"[a-z0-9]", term):
        pattern = r"(?<![a-z0-9_])" + pattern
    if re.search(r"[a-z0-9]$", term):
        pattern += r"(?![a-z0-9_])"
    return len(re.findall(pattern, normalized(text)))


def score(reference, hypothesis, expected, forbidden, tail=None):
    ref_han, hyp_han = HAN.findall(reference), HAN.findall(hypothesis)
    ref_tokens, hyp_tokens = tokens(reference), tokens(hypothesis)
    expected_rows = []
    for item in expected:
        term, count = (item, 1) if isinstance(item, str) else (item["term"], item.get("count", 1))
        actual = term_count(hypothesis, term)
        expected_rows.append({"term": term, "expected": count, "actual": actual, "exact": actual == count})
    forbidden_rows = [{"term": term, "actual": term_count(hypothesis, term)} for term in forbidden]
    tail_tokens = tokens(tail) if tail else ref_tokens[-1:]
    return {
        "han_edit": distance(ref_han, hyp_han), "han_ref": len(ref_han),
        "mixed_edit": distance(ref_tokens, hyp_tokens), "mixed_ref": len(ref_tokens),
        "expected_terms": expected_rows, "forbidden_terms": forbidden_rows,
        "tail_ref": tail if tail else (tail_tokens[-1] if tail_tokens else ""),
        "tail_error": bool(tail_tokens and hyp_tokens[-len(tail_tokens):] != tail_tokens),
    }


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("音频必须是 16 kHz 单声道 PCM16 WAV")
        frames = wav.getnframes()
        if not 0 < frames <= SAMPLE_RATE * 60:
            raise ValueError("单条 WAV 必须在 0–60 秒之间")
        pcm = wav.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError("WAV 文件不完整")
    return pcm


def load_cases(manifest):
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("manifest 必须是非空 JSON 数组")
    ids = set()
    cases = []
    for item in raw:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip()
                                                for k in ("id", "wav", "reference")):
            raise ValueError("每项需要非空 id、wav、reference")
        if item["id"] in ids:
            raise ValueError("重复 case id")
        ids.add(item["id"])
        path = (manifest.parent / item["wav"]).resolve()
        pcm = read_wav(path)
        cuts = item.get("cuts_ms", [])
        if not isinstance(cuts, list) or any(type(x) is not int for x in cuts) or cuts != sorted(set(cuts)):
            raise ValueError(f"{item['id']}: cuts_ms 应为递增整数列表")
        bounds = [0] + [x * 16 * 2 for x in cuts] + [len(pcm)]
        if any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise ValueError(f"{item['id']}: 分段必须在音频内部")
        for key in ("forbidden", "domain_hotwords"):
            if not isinstance(item.get(key, []), list) or any(
                    not isinstance(x, str) or not x.strip() for x in item.get(key, [])):
                raise ValueError(f"{item['id']}: {key} 必须是非空字符串列表")
        expected = item.get("expected", [])
        if not isinstance(expected, list) or any(
                not (isinstance(x, str) and x.strip() or isinstance(x, dict)
                     and isinstance(x.get("term"), str) and x["term"].strip()
                     and type(x.get("count", 1)) is int and x.get("count", 1) > 0)
                for x in expected):
            raise ValueError(f"{item['id']}: expected 需要术语或 term/count 对象")
        for key in ("window", "title", "prior", "tail"):
            if key in item and not isinstance(item[key], str):
                raise ValueError(f"{item['id']}: {key} 必须是字符串")
        cases.append((item, pcm, bounds))
    return cases


def load_term_prefs(path):
    # Explicit allowlist: never include model addresses, keys, or other prefs in reports.
    relevant = ("coding_mode", "project_hotwords", "hotwords", "correction_rules")
    prefs = {k: DEFAULT_PREFS[k] for k in relevant}
    if path:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("词表配置必须是 JSON 对象")
        for k in relevant:
            if k in raw and isinstance(raw[k], type(prefs[k])):
                prefs[k] = raw[k]
    return prefs


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def endpoint_url(endpoint):
    parsed = urllib.parse.urlsplit(endpoint)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.username or parsed.password or parsed.path not in ("", "/")
            or parsed.query or parsed.fragment or parsed.port is None):
        raise ValueError("真实执行只允许明确指定带端口的本机 loopback HTTP endpoint")
    # localhost is pinned to IPv4 loopback; do not rely on host mappings.
    host = "[::1]" if parsed.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{parsed.port}/transcribe"


class ASRHTTP:
    def __init__(self, endpoint, timeout):
        self.url = endpoint_url(endpoint)
        self.health_url = self.url.rsplit("/", 1)[0] + "/health"
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def health_identity(self):
        # Explicit --run only. Never discover services or expose model paths.
        request = urllib.request.Request(self.health_url, method="GET")
        with self.opener.open(request, timeout=min(5, self.timeout)) as response:
            data = json.load(response)
        if (data.get("loaded") is not True or not isinstance(data.get("model"), str)
                or not data["model"] or type(data.get("pid")) is not int):
            raise ValueError("本机 ASR worker 未加载或身份信息无效")
        keys = ("model", "backend", "device", "precision", "pid", "instance")
        identity = tuple(data.get(k) for k in keys)
        public = {k: data.get(k) for k in ("backend", "device", "precision")}
        public["model"] = Path(data["model"]).name
        return identity, public

    def __call__(self, pcm, context, case_id, variant, index):
        import numpy as np
        audio = np.frombuffer(pcm, dtype="<i2").astype("<f4") / 32768.0
        headers = {"Content-Type": "application/octet-stream"}
        if context:
            headers["X-ASR-Context"] = urllib.parse.quote(context)
        request = urllib.request.Request(self.url, data=audio.astype("<f4", copy=False).tobytes(),
                                         headers=headers, method="POST")
        with self.opener.open(request, timeout=self.timeout) as response:
            data = json.load(response)
        if not isinstance(data.get("text"), str):
            raise ValueError("ASR 响应缺少 text")
        return data["text"].strip()


class MockASR:
    """Explicit scripted responses. Never fabricate results or use references as predictions."""
    def __init__(self, path):
        self.responses = json.loads(path.read_text(encoding="utf-8"))

    def __call__(self, pcm, context, case_id, variant, index):
        value = self.responses[case_id][variant][index]
        if not isinstance(value, str):
            raise ValueError("mock 响应必须为字符串")
        return value.strip()


def run_case(case, pcm, bounds, prefs, variant, infer):
    segmented = variant.startswith("segmented_")
    if segmented and len(bounds) <= 2:
        return None
    pieces = [pcm[a:b] for a, b in zip(bounds, bounds[1:])] if segmented else [pcm]
    prior = case.get("prior", "")
    transcript = []
    segments = []
    for i, piece in enumerate(pieces):
        last = (prior + "\n" + "\n".join(transcript)).strip()
        current = select_terms(prefs, case.get("window", "ChatGPT"), last[-600:], case.get("title", ""))[:6]
        if variant in ("no_context", "segmented_no_context"):
            ctx = ""
        elif variant in ("current", "segmented_current"):
            ctx = build_asr_context(current, last[-120:])
        else:
            domain = case.get("domain_hotwords") or current
            # Full available context is bounded by worker's 400-char header budget.
            ctx = build_asr_context(domain, last if segmented else last[-120:])
        start = time.perf_counter()
        raw = infer(piece, ctx, case["id"], variant, i)
        elapsed = (time.perf_counter() - start) * 1000
        transcript.append(raw)
        segments.append({"audio_ms": len(piece) * 1000 / (SAMPLE_RATE * 2),
                         "context": ctx, "raw": raw, "request_ms": round(elapsed, 3)})
    raw = (" ".join(transcript) if segmented else transcript[0]).strip()
    return {"id": case["id"], "variant": variant, "reference": case["reference"],
            "audio_sha256": hashlib.sha256(pcm).hexdigest(), "raw": raw,
            "segments": segments, "latency_ms": sum(s["request_ms"] for s in segments),
            "score": score(case["reference"], raw, case.get("expected", []),
                           case.get("forbidden", []), case.get("tail"))}


def aggregate(rows):
    result = {}
    for variant in VARIANTS:
        group = [r for r in rows if r["variant"] == variant]
        if not group:
            continue
        scores = [r["score"] for r in group]
        han = sum(s["han_ref"] for s in scores)
        mixed = sum(s["mixed_ref"] for s in scores)
        expected = [x for s in scores for x in s["expected_terms"]]
        forbidden = [x for s in scores for x in s["forbidden_terms"]]
        lat = sorted(r["latency_ms"] for r in group)
        result[variant] = {
            "cases": len(group),
            "han_cer": sum(s["han_edit"] for s in scores) / han if han else None,
            "mixed_token_error": sum(s["mixed_edit"] for s in scores) / mixed if mixed else None,
            "expected_term_exact": sum(t["exact"] for t in expected) / len(expected) if expected else None,
            "forbidden_term_hit_rate": sum(t["actual"] > 0 for t in forbidden) / len(forbidden) if forbidden else None,
            "tail_error_rate": sum(s["tail_error"] for s in scores) / len(group),
            "latency_ms_p50": statistics.median(lat),
            "latency_ms_p95": lat[max(0, math.ceil(len(lat) * .95) - 1)],
        }
    return result


def save_report(path, report):
    # Never overwrite previous evaluations and never write world-readable transcripts.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--prefs", type=Path, help="optional current terms; credentials ignored")
    parser.add_argument("--run", action="store_true", help="explicitly use already-loaded local worker")
    parser.add_argument("--endpoint", help="http://127.0.0.1:PORT (only with --run)")
    parser.add_argument("--mock-responses", type=Path, help="explicit scripted outputs, marked simulated")
    parser.add_argument("--output", type=Path, help="new mode-0600 JSON report")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)
    if args.run != bool(args.endpoint) or (args.run and args.mock_responses):
        parser.error("真实执行必须同时指定 --run --endpoint；不能与 mock 同用")
    if (args.run or args.mock_responses) and not args.output:
        parser.error("真实或模拟执行均须指定新的 --output 路径")
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("timeout 必须为有限正数")
    if args.output and args.output.exists():
        parser.error("输出文件已存在，不覆盖")
    try:
        cases = load_cases(args.manifest)
        prefs = load_term_prefs(args.prefs)
        requests = sum(3 + (3 * (len(b) - 1) if len(b) > 2 else 0) for _, _, b in cases)
        if not args.run and not args.mock_responses:
            plan = {"mode": "dry-run", "cases": len(cases), "planned_requests": requests,
                    "segmented_cases": sum(len(b) > 2 for _, _, b in cases),
                    "variants": list(VARIANTS), "network_requests": 0}
            if args.output:
                save_report(args.output, plan)
            print(json.dumps(plan, ensure_ascii=False))
            return 0
        infer = ASRHTTP(args.endpoint, args.timeout) if args.run else MockASR(args.mock_responses)
        identity, model_info = infer.health_identity() if args.run else (None, None)
        rows = []
        for case, pcm, bounds in cases:
            for variant in VARIANTS:
                row = run_case(case, pcm, bounds, prefs, variant, infer)
                if row:
                    rows.append(row)
        if args.run and infer.health_identity()[0] != identity:
            print("评测失败：前后 ASR worker 身份变化，不能进行有效比较。", file=sys.stderr)
            return 1
        paired_ids = {case["id"] for case, _, bounds in cases if len(bounds) > 2}
        summaries = {"full_all_cases": aggregate([r for r in rows if not r["variant"].startswith("segmented_")]),
                     "paired_segmented_subset": aggregate([r for r in rows if r["id"] in paired_ids])}
        report = {"mode": "real_raw_asr" if args.run else "mock_simulated",
                  "endpoint": endpoint_url(args.endpoint) if args.run else None,
                  "model": model_info, "term_prefs": prefs, "results": rows,
                  "summary": summaries}
        save_report(args.output, report)
        print(json.dumps({"mode": report["mode"], "summary": summaries}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, wave.Error) as exc:
        # No transcription, HTTP response body, credentials or full config in stdout.
        print(f"评测停止：{type(exc).__name__}；请检查 WAV、manifest、输出或本地服务。", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
