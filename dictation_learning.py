"""Private, review-first vocabulary learning. Does not record, train or replace text."""

from __future__ import annotations

import datetime as dt
import http.client
import json
import os
import re
import shutil
import socket
import stat
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

DAY = 86400
LOOKBACK = 14 * DAY
MAX_ROWS = 400
MAX_CANDIDATES = 64
MAX_SELECTIONS = 12
MAX_RANK_TOKENS = 1024
PERIODS = {"off": 0, "daily": DAY, "weekly": 7 * DAY}
GROUPS = {"gpu": "模型与显卡", "web": "前端开发", "general": "通用"}
MARKERS = {
    "gpu": r"\bgpu\b|llama|rocm|cuda|显卡|显存|量化|推理|语音识别|千问|模型",
    "web": r"typescript|javascript|react|pnpm|vite|前端|网页|浏览器|\.tsx?\b",
}
TERM = re.compile(r"(?:[A-Za-z][A-Za-z0-9_+#.-]{1,27}|[\u3400-\u9fff]{2,8})\Z")
EN = re.compile(r"(?<![A-Za-z0-9_.-])[A-Za-z][A-Za-z0-9_+#.-]{1,27}(?![A-Za-z0-9_.-])")
CUT = re.compile(
    r"可以|应该|这个|那个|一下|怎么|还是|因为|所以|现在|然后|已经|这里|那里|一些|那个|我们|一个|不要|没有|目前|还有|使用|需要|[的了和与把是在有我你他它给用让将做很能到就先再去也得不啊吗吧呢想说看]"
)
DROPPED = set(
    "http https www com org net json true false null localhost return select ignore system assistant user password token api key".split()
)


class Later(Exception):
    """Retryable without loading, waking or switching a model."""


def group_of(text):
    hits = {k: len(re.findall(p, text, re.I)) for k, p in MARKERS.items()}
    best = max(hits.values())
    winners = [k for k, v in hits.items() if v == best]
    return winners[0] if best and len(winners) == 1 else "general"


def valid(word):
    return (
        isinstance(word, str)
        and bool(TERM.fullmatch(word))
        and word.lower() not in DROPPED
        and not re.search(r"[-_.]$|[-_.]{2}|\d{5}|^(?:sk[-_]|ghp_|akia)", word, re.I)
    )


def lexemes(text):
    # Mask URLs, email, paths, dense identifiers and secrets before extracting terms.
    text = re.sub(
        r"(?:https?://|[\w.-]+@|(?:~?/|[A-Za-z]:\\)|sk[-_]|ghp_|AKIA)[^\s，。；！？、]+",
        " ",
        text,
        flags=re.I,
    )
    vals = set(EN.findall(text))
    for chunk in re.findall(r"[\u3400-\u9fff]+", text):
        vals.update(CUT.split(chunk))
    return {w for w in vals if valid(w)}


def history_rows(path, now):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            before = os.fstat(f.fileno())
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_uid != os.getuid()
                or before.st_nlink != 1
            ):
                raise OSError("历史日志不是当前用户的普通文件")
            size = f.seek(0, os.SEEK_END)
            offset = max(0, size - (1 << 20))
            f.seek(offset)
            if offset:
                f.readline(1 << 20)
            lines = f.read(1 << 20).splitlines()[-MAX_ROWS:]
    except FileNotFoundError:
        return
    seen = set()
    for line in lines:
        if len(line) > 24576:
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("delivery") != "sent":
                continue
            when = dt.datetime.fromisoformat(row["ts"])
            if when.tzinfo is None or not now - LOOKBACK <= when.timestamp() <= now:
                continue
            raw, final = row["raw"], row["final"]
            if not all(isinstance(x, str) and 0 < len(x) <= 2400 for x in (raw, final)):
                continue
            identity = (row["ts"], raw, final)
            if identity not in seen:
                seen.add(identity)
                yield when, raw, final
        except (
            KeyError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
            OSError,
        ):
            continue


def collect(path, prefs, now):
    # Evidence unit is a distinct delivered segment, never number of mentions.
    known = {w.casefold() for w in prefs.get("hotwords", []) if isinstance(w, str)}
    stats = {}
    n = 0
    for when, raw, final in history_rows(path, now):
        n += 1
        scope = group_of(raw)
        left, right = lexemes(raw), lexemes(final)
        a, b = {w.casefold() for w in left}, {w.casefold() for w in right}
        spellings = {w.casefold(): w for w in sorted(left | right)}
        for k in a | b:
            if k in known:
                continue
            item = stats.setdefault((scope, k), [Counter(), 0, 0, set()])
            item[0][spellings[k]] += 1
            item[1] += k in a
            item[2] += k in b - a
            item[3].add(when.date().isoformat())
    records = []
    for (scope, k), (forms, raw, edited, days) in stats.items():
        if raw + edited < 2:
            continue
        word = forms.most_common(1)[0][0]
        records.append(
            {
                "term": word,
                "group": scope,
                "raw": raw,
                "edited_only": edited,
                "days": len(days),
                "last_day": max(days),
            }
        )
    records.sort(
        key=lambda x: (
            -(x["raw"] + x["edited_only"]),
            -x["days"],
            x["term"],
            x["group"],
        )
    )
    return n, records[:MAX_CANDIDATES]


def private_state(file, data):
    ancestor = next((p for p in file.parents if p.exists()), Path("/"))
    if shutil.disk_usage(ancestor).free < 5 * (1 << 30):
        raise OSError("剩余空间不足 5 GiB，未写入")
    file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if file.parent.is_symlink() or file.parent.stat().st_uid != os.getuid():
        raise OSError("学习目录不是当前用户的私有目录")
    file.parent.chmod(0o700)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=file.parent, encoding="utf8", delete=False
        ) as f:
            tmp = Path(f.name)
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, file)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def initial():
    return {
        "interval": "off",
        "last": 0,
        "last_attempt": 0,
        "rows": 0,
        "pending": [],
        "reviewed": {},
    }


def key(row):
    return row["group"] + ":" + row["term"].casefold()


class Store:
    def __init__(self, file):
        self.file = Path(file)
        self.lock = threading.RLock()
        self.state = initial()
        self.error = False
        try:
            if self.file.is_symlink() or self.file.parent.is_symlink():
                raise ValueError()
            if self.file.exists():
                s = self.file.stat()
                if (
                    not stat.S_ISREG(s.st_mode)
                    or s.st_uid != os.getuid()
                    or s.st_size > 2 * 1024 * 1024
                ):
                    raise ValueError()
                source = json.loads(self.file.read_text("utf8"))
                st = {k: source[k] for k in initial()}
                if (
                    st["interval"] not in PERIODS
                    or any(
                        type(st[k]) not in (float, int) or not 0 <= st[k] < 1e12
                        for k in ("last", "last_attempt", "rows")
                    )
                    or not isinstance(st["pending"], list)
                    or len(st["pending"]) > 64
                    or not isinstance(st["reviewed"], dict)
                    or len(st["reviewed"]) > 2048
                ):
                    raise ValueError()
                for row in st["pending"] + list(st["reviewed"].values()):
                    if not (
                        isinstance(row, dict)
                        and valid(row.get("term"))
                        and row.get("group") in GROUPS
                        and all(
                            type(row.get(k)) is int and 0 <= row[k] <= MAX_ROWS
                            for k in ("raw", "edited_only", "days")
                        )
                        and isinstance(row.get("last_day"), str)
                        and re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["last_day"])
                    ):
                        raise ValueError()
                for k, v in st["reviewed"].items():
                    if key(v) != k or v.get("decision") not in {"allow", "deny"}:
                        raise ValueError()
                self.state = st
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OSError,
            RecursionError,
        ):
            self.error = True  # Do not overwrite a corrupt/unsupported file.

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.state, ensure_ascii=False))

    def change(self, edit):
        with self.lock:
            if self.error:
                raise ValueError("学习数据不可读，原文件已保留")
            st = self.snapshot()
            edit(st)
            private_state(self.file, st)
            self.state = st

    def interval(self, value):
        if value not in PERIODS:
            raise ValueError("未知周期")
        self.change(lambda s: s.update(interval=value))

    def due(self, now):
        with self.lock:
            s = self.state
            gap = PERIODS[s["interval"]]
            return (
                not self.error
                and gap
                and now - s["last"] >= gap
                and now - s["last_attempt"] >= 900
            )

    def save_results(self, now, n, rows):
        self.change(
            lambda s: s.update(
                last=now,
                last_attempt=now,
                rows=n,
                pending=[r for r in rows if key(r) not in s["reviewed"]],
            )
        )

    def decide(self, ident, decision):
        def op(s):
            if decision == "undo":
                row = s["reviewed"].pop(ident)
                row.pop("decision", None)
                s["pending"] = [row] + [r for r in s["pending"] if key(r) != ident][:63]
                return
            if decision not in ("allow", "deny"):
                raise ValueError("未知操作")
            row = next((r for r in s["pending"] if key(r) == ident), None)
            if row is None:
                raise ValueError("建议已更新，请重新选择")
            if len(s["reviewed"]) >= 2048:
                raise ValueError("已审核词数量达到上限")
            s["reviewed"][ident] = {**row, "decision": decision}
            s["pending"] = [r for r in s["pending"] if key(r) != ident]

        self.change(op)

    def hints(self, terms, context, title):
        # Strictly local; only two of six ASR hint slots may be learned. Existing
        # user hotwords, rules and external polish prompts are never rewritten.
        group = group_of((title + " " + context)[-1200:])
        with self.lock:
            allowed = [
                r
                for r in reversed(tuple(self.state["reviewed"].values()))
                if r["decision"] == "allow"
            ]
        picked = []
        for scope in dict.fromkeys([group, "general"]):
            for row in allowed:
                if row["group"] == scope and row["term"].casefold() not in {
                    w.casefold() for w in picked
                }:
                    picked.append(row["term"])
                    if len(picked) == 2:
                        break
            if len(picked) == 2:
                break
        if not picked:
            return terms[:6]
        words = {w.casefold() for w in picked}
        base = [w for w in terms if w.casefold() not in words]
        return (base[:2] + picked + base[2:])[:6]


def _rank_budget(candidate_count):
    # The structured answer is at most twelve short IDs. The budget also
    # covers the model's internal reasoning, which some templates count
    # against max_tokens even when enable_thinking=False.
    return min(MAX_RANK_TOKENS, max(384, 256 + 12 * candidate_count))


def _rank_ids(response, candidate_count, budget):
    """Validate *only* a complete structured answer; diagnostic data is numeric."""
    finish = "missing"
    content_chars = reasoning_chars = completion_tokens = 0

    def reject(code, message):
        # No candidate words, response content, thinking, request bodies or keys.
        print(f"[dictation-learning] code={code} candidates={candidate_count} "
              f"max_tokens={budget} finish={finish} content_chars={content_chars} "
              f"reasoning_chars={reasoning_chars} completion_tokens={completion_tokens}",
              flush=True)
        raise Later(message)

    try:
        choice = response["choices"][0]
        message = choice["message"]
        reason = choice.get("finish_reason")
        if reason in ("stop", "length", "tool_calls", "content_filter"):
            finish = reason
        elif reason is not None:
            finish = "other"
        raw = message.get("content")
        reasoning = message.get("reasoning_content", message.get("reasoning"))
        content_chars = len(raw) if isinstance(raw, str) else 0
        reasoning_chars = len(reasoning) if isinstance(reasoning, str) else 0
        usage = response.get("usage", {})
        reported = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if type(reported) is int and 0 <= reported <= 1000000:
            completion_tokens = reported
    except (KeyError, IndexError, TypeError, AttributeError):
        reject("response_structure", "本机模型的返回结构不完整，未采用结果")
    if finish == "length":
        reject("token_limit", f"学习模型输出达到 {budget} token 上限，未采用截断结果")
    if finish != "stop":
        reject("incomplete", "学习模型未正常结束输出，未采用结果")
    if not isinstance(raw, str) or not raw.strip():
        reject("empty_content", "学习模型没有返回有效的 JSON 正文，未采用结果")
    if len(raw) > 2048:
        reject("content_too_large", "学习模型返回超出允许长度，未采用结果")

    def unique_pairs(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    try:
        out = json.loads(raw, object_pairs_hook=unique_pairs)
    except (ValueError, TypeError, RecursionError):
        reject("invalid_json", "学习模型未返回完整 JSON，未采用结果")
    if not isinstance(out, dict) or set(out) != {"ids"}:
        reject("schema_mismatch", "学习模型返回格式不符（必须只有 ids），未采用结果")
    ids = out["ids"]
    if not (isinstance(ids, list) and len(ids) <= MAX_SELECTIONS
            and all(type(i) is int and 0 <= i < candidate_count for i in ids)
            and len(set(ids)) == len(ids)):
        reject("invalid_ids", "学习模型返回了无效、重复或过多的候选编号，未采用结果")
    return ids


class LocalRanker:
    """No automatic model endpoint requests. Human-reviewable local candidates."""
    def abort(self):
        pass
    def __call__(self, rows, stop):
        if stop.is_set():
            raise Later("已让位给听写")
        return rows[:12]



class Learner:
    def __init__(self, file, history, prefs, idle, ranker=None, clock=time.time):
        self.store = Store(file)
        self.history = history
        self.prefs = prefs
        self.idle = idle
        self.ranker = ranker or LocalRanker()
        self.clock = clock
        self.guard = threading.Lock()
        self.stop_event = threading.Event()
        self.status = "未在后台分析"

    def cancel(self):
        self.stop_event.set()
        if self.guard.locked():
            self.ranker.abort()

    def launch(self, manual=False):
        if not manual and not self.store.due(self.clock()):
            return False
        if not self.idle() or not self.guard.acquire(blocking=False):
            return False
        self.stop_event.clear()
        self.status = "正在本机分析…"

        def run():
            try:
                now = self.clock()
                self.store.change(lambda s: s.update(last_attempt=now))
                n, rows = collect(self.history, self.prefs.get(), now)
                reviewed = self.store.snapshot()["reviewed"]
                fresh = [r for r in rows if key(r) not in reviewed]
                if self.stop_event.is_set() or not self.idle():
                    raise Later("已让位给听写")
                selected = self.ranker(fresh, self.stop_event) if fresh else []
                if self.stop_event.is_set() or not self.idle():
                    raise Later("已让位给听写")
                self.store.save_results(now, n, selected)
                self.status = f"已检查 {n} 条，当前有 {len(self.store.snapshot()['pending'])} 个待审核词。"
            except Later as e:
                self.status = f"{e}；未改词表。"
            except (OSError, ValueError, KeyError):
                self.status = "无法读取或保存学习记录；原词表未更改。"
            finally:
                self.guard.release()

        threading.Thread(
            target=run, daemon=True, name="dictation-private-learning"
        ).start()
        return True
