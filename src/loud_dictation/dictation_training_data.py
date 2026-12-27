"""Opt-in local speech corpus. The app never trains on, uploads or auto-labels any recording."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import queue
import re
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import threading
import time
import unicodedata
import uuid
from pathlib import Path

from slash_paths import DEFAULT_CORPUS

MOUNT = None
DEFAULT_ROOT = DEFAULT_CORPUS
GIB = 1 << 30
LIMIT = 20 * GIB
RESERVE = 35 * GIB
RETENTION = 90 * 86400
RUNTIME_RESERVE = 5 * GIB
# At most ~16 minutes of PCM per recording session. Bounded queue and RAM.
MAX_SESSION_BYTES = 32 * 1024**2
MAX_WAITING_BYTES = 64 * 1024**2
MAX_SEGMENT_BYTES = 26 * 16000 * 2
EXPORT_RESERVE = 8 * 1024**2
UID = re.compile(r"^[0-9a-f]{32}$")
SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS samples (
 id TEXT PRIMARY KEY, session_id TEXT NOT NULL, session_started_at REAL NOT NULL,
 created_at REAL NOT NULL, pcm_sha256 TEXT UNIQUE NOT NULL, duration_ms INTEGER NOT NULL,
 preroll_trimmed_ms INTEGER NOT NULL, audio_bytes INTEGER NOT NULL,
 flac_sha256 TEXT NOT NULL, raw TEXT NOT NULL, after_rules TEXT NOT NULL, candidate TEXT NOT NULL,
 delivered TEXT NOT NULL, delivery TEXT NOT NULL CHECK(delivery IN ('sent','saved')),
 polish_status TEXT NOT NULL, review_status TEXT NOT NULL DEFAULT 'pending'
 CHECK(review_status IN ('pending','confirmed','excluded')),
 gold TEXT NOT NULL DEFAULT '', gold_revision INTEGER NOT NULL DEFAULT 0,
 protected INTEGER NOT NULL DEFAULT 0 CHECK(protected IN (0,1)),
 split TEXT NOT NULL CHECK(split IN ('train','validation'))
);
CREATE INDEX IF NOT EXISTS by_time ON samples(created_at);
CREATE TABLE IF NOT EXISTS revisions(
 sample_id TEXT NOT NULL REFERENCES samples(id), revision INTEGER NOT NULL,
 changed_at REAL NOT NULL, decision TEXT NOT NULL, gold TEXT NOT NULL,
 PRIMARY KEY (sample_id, revision)
);
PRAGMA user_version=1;
"""


class StorageError(RuntimeError):
    pass


def ensure_private(path, directory=False):
    s = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not expected(s.st_mode)
        or s.st_uid != os.getuid()
        or (not directory and s.st_nlink != 1)
    ):
        raise StorageError("学习数据不是本人私有的常规文件")
    if stat.S_IMODE(s.st_mode) != (0o700 if directory else 0o600):
        raise StorageError("学习目录/文件权限不是 0700/0600")


def write_new(path, content):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    ensure_private(path)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def stable_split(when):
    # One session uses its start timestamp for all cuts, and neighboring sessions
    # within the same 30-minute interval also share the split.
    block = int(when) // 1800
    h = hashlib.sha256(f"personal-asr-split-v1:{block}".encode()).digest()
    return "validation" if int.from_bytes(h[:4], "big") % 10 < 2 else "train"


def normalize_gold(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def encode_pcm(pcm):
    # A seekable in-memory output lets libFLAC finalize sample count + MD5.
    # A pipe-output FFmpeg FLAC can report 2**63-1 frames to libsndfile,
    # which breaks real trainer/audio-review readers despite ffmpeg playback.
    import numpy as np
    import soundfile as sf

    stream = io.BytesIO()
    sf.write(
        stream, np.frombuffer(pcm, dtype="<i2"), 16000, format="FLAC", subtype="PCM_16"
    )
    data = stream.getvalue()
    if not data.startswith(b"fLaC") or len(data) > MAX_SEGMENT_BYTES * 2:
        raise StorageError("FLAC 编码异常")
    return data


def existing_ancestor(path):
    p = Path(path)
    if not p.is_absolute() or ".." in p.parts:
        raise StorageError("语料目录必须是明确的绝对路径")
    for item in (p, *p.parents):
        if item.is_symlink():
            raise StorageError("语料目录不可经过符号链接")
    while not p.exists():
        if p == p.parent:
            raise StorageError("找不到可访问的上级目录")
        p = p.parent
    if not p.is_dir():
        raise StorageError("语料目录的上级不是文件夹")
    return p


def mount_for(path):
    path = Path(path)
    ancestor = existing_ancestor(path)
    mount = next(
        (x for x in (ancestor, *ancestor.parents) if os.path.ismount(x)), Path("/")
    )
    # Conventional removable/mounted-drive locations must not silently point at
    # the root filesystem when the expected drive is absent.
    if mount == Path("/") and any(
        path.is_relative_to(base) for base in map(Path, ("/media", "/mnt", "/run/media"))
    ):
        raise StorageError("所选外盘目录未检测到挂载；请先挂载磁盘后再选择")
    return mount


def storage_options(raw=None, runtime_path=None):
    raw = raw if isinstance(raw, dict) else {}
    root = Path(raw.get("root") or DEFAULT_ROOT).expanduser()
    if not root.is_absolute():
        raise StorageError("语料目录必须填写绝对路径")
    existing_ancestor(root)
    mount = Path(raw.get("mount") or mount_for(root))
    if not mount.is_absolute():
        raise StorageError("挂载点必须为绝对路径")

    def integer(key, default, lo, hi):
        try:
            v = int(raw.get(key, default))
        except (ValueError, TypeError, OverflowError):
            raise StorageError("语料存储参数无效")
        if not lo <= v <= hi:
            raise StorageError("语料存储参数超出安全范围")
        return v

    return {
        "root": str(root),
        "mount": str(mount),
        "limit_gib": integer("limit_gib", 20, 1, 4096),
        "reserve_gib": integer("reserve_gib", 35, 1, 4096),
        "retention_days": integer("retention_days", 90, 1, 3650),
        "runtime_reserve_gib": integer("runtime_reserve_gib", 5, 1, 4096),
    }


def dataset_from_config(raw=None, runtime_path=None):
    cfg = storage_options(raw, runtime_path)
    return Dataset(
        cfg["root"],
        mount=cfg["mount"],
        limit=cfg["limit_gib"] * GIB,
        reserve=cfg["reserve_gib"] * GIB,
        retention=cfg["retention_days"] * 86400,
        runtime_reserve=cfg["runtime_reserve_gib"] * GIB,
        runtime_path=runtime_path or Path.home(),
    )


class Dataset:
    def __init__(
        self,
        root=DEFAULT_ROOT,
        *,
        mount=MOUNT,
        limit=LIMIT,
        reserve=RESERVE,
        retention=RETENTION,
        runtime_reserve=RUNTIME_RESERVE,
        runtime_path=None,
        encoder=encode_pcm,
        clock=time.time,
    ):
        self.root = Path(root)
        self.mount = Path(mount) if mount else None
        self.limit = limit
        self.reserve = reserve
        self.retention = retention
        self.runtime_reserve = runtime_reserve
        self.runtime_path = Path(runtime_path or Path.home()).expanduser()
        self.encoder = encoder
        self.clock = clock
        self.lock = threading.RLock()
        self.db = self.root / "dataset.sqlite3"
        self.audio = self.root / "audio"
        self.exports = self.root / "exports"

    def options(self):
        return {
            "root": str(self.root),
            "mount": str(self.mount or mount_for(self.root)),
            "limit_gib": self.limit // GIB,
            "reserve_gib": self.reserve // GIB,
            "retention_days": self.retention // 86400,
            "runtime_reserve_gib": self.runtime_reserve // GIB,
        }

    def validate_location(self):
        anchor = existing_ancestor(self.root)
        if self.mount:
            if (
                not self.mount.is_absolute()
                or self.mount.is_symlink()
                or not os.path.ismount(self.mount)
                or not self.root.is_relative_to(self.mount)
                or anchor.stat().st_dev != self.mount.stat().st_dev
            ):
                raise StorageError("指定语料盘未正确挂载；不会回退到其他磁盘")
        if not os.access(anchor, os.W_OK | os.X_OK):
            raise StorageError("语料目录上级不可写")
        if self.root.exists():
            ensure_private(self.root, True)
            if not self.db.exists() and any(
                p.name != "trainer" for p in self.root.iterdir()
            ):
                raise StorageError("目录含已有非语料文件；请选择专用空目录或现有语料库")
        return anchor

    def check_prospective(self):
        # Settings validation only: no creation/expiry/deletion.
        anchor = self.validate_location()
        if not self._runtime_room() or shutil.disk_usage(anchor).free < self.reserve:
            raise StorageError("设定的磁盘预留空间不足；目录/策略未更改")
        if self.db.exists():
            used = self.used_bytes()
            with self.connect() as conn:
                ids = conn.execute(
                    "SELECT id FROM samples WHERE protected=0 AND review_status='pending'"
                ).fetchall()
            reclaim = 0
            for (ident,) in ids:
                try:
                    reclaim += self.audio_path(ident).stat().st_size
                except (StorageError, OSError):
                    pass
            if used - reclaim > self.limit:
                raise StorageError(
                    "新容量小于受保护或未知文件总量；未删除资料，原策略保留"
                )

    def _runtime_room(self):
        return (
            min(
                shutil.disk_usage("/").free,
                shutil.disk_usage(existing_ancestor(self.runtime_path)).free,
            )
            >= self.runtime_reserve
        )

    def _check(self, create=False):
        self.validate_location()
        if create:
            # Create only absent components. Never chmod existing unrelated parents.
            for path in reversed(
                [p for p in (self.root, *self.root.parents) if not p.exists()]
            ):
                path.mkdir(mode=0o700)
                ensure_private(path, True)
            for p in (self.audio, self.exports):
                p.mkdir(mode=0o700, exist_ok=True)
                ensure_private(p, True)
        else:
            for p in (self.root, self.audio, self.exports):
                ensure_private(p, True)
        if self.mount and self.root.stat().st_dev != self.mount.stat().st_dev:
            raise StorageError("语料目录不在设定文件系统")
        if not self.db.exists() and create:
            write_new(self.db, b"")
        ensure_private(self.db)
        for suf in ("-journal", "-wal", "-shm"):
            p = Path(str(self.db) + suf)
            if p.exists() or p.is_symlink():
                ensure_private(p)

    @contextlib.contextmanager
    def connect(self, create=False):
        with self.lock:
            self._check(create)
            conn = sqlite3.connect(self.db, timeout=2)
            conn.row_factory = sqlite3.Row
            try:
                conn.execute("PRAGMA foreign_keys=ON")
                ver = conn.execute("PRAGMA user_version").fetchone()[0]
                if ver == 0 and create:
                    conn.executescript(SCHEMA)
                elif ver != 1:
                    raise StorageError("不支持的采集数据库版本")
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()

    def enabled(self):
        if not self.db.exists():
            return False
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key='capture'"
            ).fetchone()
            return bool(row and row[0] == "1")

    def set_enabled(self, value):
        # Default-off until explicitly enabled. Disable preserves the corpus.
        if not value and not self.db.exists():
            return
        if value and (
            shutil.disk_usage(self.validate_location()).free < self.reserve
            or not self._runtime_room()
        ):
            raise StorageError("磁盘空间不足，尚未启用采集")
        with self.connect(create=value) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO settings VALUES('capture',?)",
                ("1" if value else "0",),
            )

    def audio_path(self, ident):
        if not UID.fullmatch(ident):
            raise StorageError("样本 ID 无效")
        ensure_private(self.root, True)
        ensure_private(self.audio, True)
        p = self.audio / (ident + ".flac")
        ensure_private(p)
        return p

    def used_bytes(self):
        # Count unknown files too, but never follow or remove them.
        total = 0
        for base, dirs, names in os.walk(self.root, followlinks=False):
            for n in names:
                s = (Path(base) / n).lstat()
                total += s.st_size
        return total

    def _remove_offline_candidate(self, ident):
        if not UID.fullmatch(ident):
            raise StorageError("无效样本 ID")
        folder = self.root / "offline_prelabels" / ident
        if folder.exists() or folder.is_symlink():
            from dictation_prelabel import remove_for_sample

            remove_for_sample(self.root, ident)

    def _delete_pending(self, conn, ident):
        row = conn.execute(
            "SELECT * FROM samples WHERE id=? AND review_status='pending' AND protected=0",
            (ident,),
        ).fetchone()
        if not row:
            return False
        p = self.audio / (ident + ".flac")
        self._remove_offline_candidate(ident)
        if p.exists() or p.is_symlink():
            self.audio_path(ident).unlink()
        conn.execute("DELETE FROM revisions WHERE sample_id=?", (ident,))
        conn.execute("DELETE FROM samples WHERE id=?", (ident,))
        return True

    def prune_expired(self):
        with self.connect() as conn:
            for row in conn.execute(
                "SELECT id FROM samples WHERE protected=0 AND review_status='pending' AND created_at<?",
                (self.clock() - self.retention,),
            ).fetchall():
                self._delete_pending(conn, row[0])
                conn.commit()

    def _room(self, conn, needed, *, prune=True):
        if not self._runtime_room():
            raise StorageError("运行盘预留空间不足，暂停采集")
        used = self.used_bytes()
        free = shutil.disk_usage(self.root).free
        quota_need = max(0, used + needed - self.limit)
        free_need = max(0, self.reserve + needed - free)
        if not prune:
            if quota_need or free_need:
                raise StorageError("空间不足；本次导出不会删除任何旧资料")
            return
        # Plan the entire reclaim set before deleting anything.
        rows = conn.execute(
            "SELECT id,created_at FROM samples WHERE protected=0 AND review_status='pending' ORDER BY created_at"
        ).fetchall()
        available = []
        for row in rows:
            try:
                p = self.audio_path(row[0])
                st = p.stat()
                available.append(
                    (row[0], row[1], st.st_size, min(st.st_size, st.st_blocks * 512))
                )
            except (OSError, StorageError):
                continue
        if (
            sum(x[2] for x in available) < quota_need
            or sum(x[3] for x in available) < free_need
        ):
            raise StorageError(
                "空间不足；即使回收全部可清样本也不够。未删除任何样本，采集暂停"
            )
        plan = []
        q = f = 0
        expire = self.clock() - self.retention
        for item in available:
            if item[1] < expire:
                plan.append(item)
                q += item[2]
                f += item[3]
        selected = {x[0] for x in plan}
        for item in available:
            if q >= quota_need and f >= free_need:
                break
            if item[0] not in selected:
                plan.append(item)
                q += item[2]
                f += item[3]
        for item in plan:
            self._delete_pending(conn, item[0])
            conn.commit()
        if (
            self.used_bytes() + needed > self.limit
            or shutil.disk_usage(self.root).free < self.reserve + needed
        ):
            raise StorageError("空间并发变化，暂停采集；不会继续删除样本")

    def add(self, info, pcm, valid=lambda: True):
        if not (
            isinstance(pcm, bytes)
            and 4800 <= len(pcm) <= MAX_SEGMENT_BYTES
            and len(pcm) % 2 == 0
            and UID.fullmatch(info["session_id"])
            and info["delivery"] in ("sent", "saved")
            and (info.get("delivery_outcome", info["delivery"]) == info["delivery"]
                 or (info["delivery"] == "saved" and info.get("delivery_outcome") == "uncertain"))
            and isinstance(info.get("raw"), str)
            and len(info["raw"]) <= 12000
            and info["raw"].strip()
            and valid()
        ):
            return None
        pk = digest(pcm)
        with self.connect() as conn:
            if (
                not valid()
                or conn.execute(
                    "SELECT 1 FROM samples WHERE pcm_sha256=?", (pk,)
                ).fetchone()
            ):
                return None
            if (
                conn.execute(
                    "SELECT value FROM settings WHERE key='capture'"
                ).fetchone()[0]
                != "1"
            ):
                return None
            # Conservative preallocation headroom covers FLAC + small DB/journal.
            self._room(conn, MAX_SEGMENT_BYTES * 2 + (1 << 20))
            if not valid():
                return None
            flac = self.encoder(pcm)
            if not valid():
                return None
            ident = uuid.uuid4().hex
            file = self.audio / (ident + ".flac")
            vals = (
                ident,
                info["session_id"],
                info["session_started_at"],
                self.clock(),
                pk,
                len(pcm) * 1000 // 32000,
                info["preroll_trimmed_ms"],
                len(flac),
                digest(flac),
                info["raw"],
                "",
                "",
                "",
                info["delivery"],
                "not_collected",
                stable_split(info["session_started_at"]),
            )
            self._room(conn, len(flac) + (1 << 20))
            try:
                write_new(file, flac)
                if not valid():
                    file.unlink()
                    return None
                conn.execute(
                    """INSERT INTO samples(id,session_id,session_started_at,created_at,pcm_sha256,duration_ms,
                  preroll_trimmed_ms,audio_bytes,flac_sha256,raw,after_rules,candidate,delivered,delivery,polish_status,split)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    vals,
                )
                # Optional provenance created only on a newly authorized sample.
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS capture_meta(sample_id TEXT PRIMARY KEY REFERENCES samples(id) ON DELETE CASCADE, segment_index INTEGER, raw_only INTEGER NOT NULL DEFAULT 1)"
                )
                ordinal = info.get("segment_index")
                if type(ordinal) is not int or ordinal < 1:
                    ordinal = None
                conn.execute(
                    "INSERT INTO capture_meta(sample_id,segment_index,raw_only) VALUES(?,?,1)",
                    (ident, ordinal),
                )
                # Keep the established schema-1 delivery column compatible
                # while explicitly distinguishing uncertain attempted pastes.
                if info.get("delivery_outcome") == "uncertain":
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS capture_delivery_meta(sample_id TEXT PRIMARY KEY REFERENCES samples(id) ON DELETE CASCADE, delivery_outcome TEXT NOT NULL CHECK(delivery_outcome='uncertain'))"
                    )
                    conn.execute("INSERT INTO capture_delivery_meta VALUES(?,?)", (ident, "uncertain"))
                conn.commit()
            except BaseException:
                # Only this wholly new, uncommitted ID can be removed.
                if file.exists() and not file.is_symlink():
                    file.unlink()
                raise
        return ident

    def list(self, status="pending", limit=200):
        if not self.db.exists():
            return []
        if status not in ("pending", "confirmed", "excluded"):
            raise ValueError("invalid status")
        with self.connect() as conn:
            has_meta = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='capture_meta'"
            ).fetchone()
            has_delivery = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='capture_delivery_meta'"
            ).fetchone()
            columns = "s.*"
            joins = ""
            if has_meta:
                columns += ",m.segment_index,m.raw_only"
                joins += " LEFT JOIN capture_meta m ON s.id=m.sample_id"
            if has_delivery:
                columns += ",COALESCE(dm.delivery_outcome,s.delivery) AS delivery_outcome"
                joins += " LEFT JOIN capture_delivery_meta dm ON s.id=dm.sample_id"
            else:
                columns += ",s.delivery AS delivery_outcome"
            query = f"SELECT {columns} FROM samples s{joins} WHERE s.review_status=? ORDER BY s.created_at DESC LIMIT ?"
            return [dict(r) for r in conn.execute(query, (status, min(limit, 500)))]

    def stats(self):
        if not self.db.exists():
            return {
                "bytes": 0,
                "pending": 0,
                "confirmed": 0,
                "excluded": 0,
                "confirmed_ms": 0,
            }
        with self.connect() as conn:
            g = conn.execute(
                "SELECT review_status,count(*),sum(duration_ms) FROM samples GROUP BY review_status"
            ).fetchall()
        return {
            "bytes": self.used_bytes(),
            "pending": 0,
            "confirmed": 0,
            "excluded": 0,
            "confirmed_ms": 0,
            **{r[0]: r[1] for r in g},
            **{"confirmed_ms": next((r[2] for r in g if r[0] == "confirmed"), 0)},
        }

    def review(self, ident, decision, text="", verified=False):
        if not UID.fullmatch(ident) or decision not in (
            "confirmed",
            "excluded",
            "pending",
        ):
            raise ValueError("invalid sample review")
        if decision == "confirmed":
            text = text.strip()
            if (
                not verified
                or not normalize_gold(text)
                or len(text) > 6000
                or any(
                    unicodedata.category(c) == "Cc" and c not in "\t\n" for c in text
                )
                or "<asr_text>" in text
            ):
                raise ValueError("请试听当前片段并手工确认真实逐字稿")
            self.audio_path(ident)
        else:
            text = ""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM samples WHERE id=?", (ident,)).fetchone()
            if not row:
                raise ValueError("样本已不存在")
            n = row["gold_revision"] + 1
            conn.execute(
                "INSERT INTO revisions VALUES(?,?,?,?,?)",
                (ident, n, self.clock(), decision, text),
            )
            conn.execute(
                "UPDATE samples SET review_status=?,gold=?,gold_revision=?,protected=1 WHERE id=?",
                (decision, text, n, ident),
            )

    def delete_explicit(self, ident):
        if not UID.fullmatch(ident):
            raise ValueError("样本 ID 无效")
        with self.connect() as conn:
            if not conn.execute(
                "SELECT 1 FROM samples WHERE id=?", (ident,)
            ).fetchone():
                return
            p = self.audio_path(ident)
            self._remove_offline_candidate(ident)
            p.unlink()
            conn.execute("DELETE FROM revisions WHERE sample_id=?", (ident,))
            conn.execute("DELETE FROM samples WHERE id=?", (ident,))

    def assert_export_current(self, manifest):
        # The export is immutable for reproducibility, but consent to reuse a
        # given gold revision can be withdrawn. Recheck before any new run.
        if (
            manifest.get("schema_version") != 1
            or not isinstance(manifest.get("samples"), list)
            or not manifest["samples"]
        ):
            raise StorageError("训练快照格式无效")
        with self.connect() as conn:
            for meta in manifest["samples"]:
                ident = meta["id"]
                if not UID.fullmatch(ident):
                    raise StorageError("训练快照 ID 无效")
                row = conn.execute(
                    "SELECT review_status,gold_revision,pcm_sha256,flac_sha256,gold FROM samples WHERE id=?",
                    (ident,),
                ).fetchone()
                if (
                    not row
                    or row["review_status"] != "confirmed"
                    or any(
                        row[k] != meta[k]
                        for k in ("gold_revision", "pcm_sha256", "flac_sha256", "gold")
                    )
                ):
                    raise StorageError(
                        "训练快照中有已撤回、改写或删除的样本；请重新生成快照"
                    )
        return True

    def export(self):
        with self.connect() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM samples WHERE review_status='confirmed' AND gold!='' ORDER BY session_started_at,created_at,id"
                )
            ]
            # Exact repeated text is kept once per snapshot, even if its recording differs.
            # Stable ordering makes policy deterministic and independent of labels.
            seen = set()
            accepted = []
            for r in rows:
                key = normalize_gold(r["gold"])
                if not key or key in seen:
                    continue
                seen.add(key)
                path = self.audio_path(r["id"])
                audio = path.read_bytes()
                if len(audio) != r["audio_bytes"] or digest(audio) != r["flac_sha256"]:
                    raise StorageError("样本音频校验失败，未导出")
                accepted.append((r, path))
            if not accepted:
                raise StorageError("尚无人工确认的真实逐字稿")
            ident = uuid.uuid4().hex
            dest = self.exports / ident
            by = {"train": [], "validation": []}
            meta = []
            for r, p in accepted:
                by[r["split"]].append(
                    {
                        "audio": str(p.resolve()),
                        "text": "language Chinese<asr_text>" + r["gold"],
                    }
                )
                meta.append(
                    {
                        k: r[k]
                        for k in (
                            "id",
                            "session_id",
                            "session_started_at",
                            "created_at",
                            "pcm_sha256",
                            "flac_sha256",
                            "duration_ms",
                            "preroll_trimmed_ms",
                            "gold_revision",
                            "split",
                        )
                    }
                    | {"audio": str(p.resolve()), "gold": r["gold"]}
                )
            counts = {k: len(v) for k, v in by.items()}
            manifest = {
                "schema_version": 1,
                "created_at": self.clock(),
                "source": "local-voiced-explicit-human-confirmed",
                "original_32_holdout": "excluded from this corpus; external unchanged",
                "split_policy": "sha256(UTC_30_minute_session_start_bucket) modulo 10 (0,1 validation); exact normalized gold dedup across both; pcm SHA256 unique",
                "counts": counts,
                "skipped_duplicate_text": len(rows) - len(accepted),
                "duration_ms": sum(r["duration_ms"] for r, _ in accepted),
                "samples": meta,
            }
            files = {
                k + ".jsonl": (
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in v)
                    + ("\n" if v else "")
                ).encode()
                for k, v in by.items()
            }
            manifest["file_sha256"] = {
                name: digest(content) for name, content in files.items()
            }
            files["manifest.json"] = json.dumps(
                manifest, ensure_ascii=False, indent=2
            ).encode()
            self._room(
                conn, sum(map(len, files.values())) + EXPORT_RESERVE, prune=False
            )
            # Publish only an entire verified snapshot; no in-place replacement.
            stage = Path(tempfile.mkdtemp(dir=self.exports, prefix=".stage-"))
            try:
                ensure_private(stage, True)
                for name, content in files.items():
                    write_new(stage / name, content)
                os.rename(stage, dest)
            finally:
                if stage.exists():
                    for name in files:
                        p = stage / name
                        if p.exists():
                            p.unlink()
                    stage.rmdir()
            return dest, manifest


class Collector:
    """Session-bound RAM buffering; all encoding and persistent writes are outside ASR."""

    def __init__(self, data=None, config_error=None):
        self.data = data or Dataset()
        self.config_error = config_error
        self.lock = threading.RLock()
        self.toggle_lock = threading.Lock()
        self.tasks = queue.Queue(maxsize=8)
        self.active = {}
        self.waiting = 0
        self.epoch = 0
        self.enabled = False
        self.status = "未启用音频采集"
        self.closed = False
        try:
            if self.config_error:
                raise StorageError(self.config_error)
            self.enabled = self.data.enabled()
            if self.enabled:
                self.status = "采集已启用（仅主动听写）"
        except (StorageError, OSError, sqlite3.Error):
            self.status = "语料磁盘或私有数据库不可用；采集未启用"
        self.worker = threading.Thread(
            target=self._run, name="dictation-corpus-save", daemon=True
        )
        self.worker.start()

    def configure(self, new_data, persist):
        with self.toggle_lock:
            new_data.check_prospective()
            with self.lock:
                if self.active or self.waiting or not self.tasks.empty():
                    raise StorageError("仍有语料待写入，请等待本轮完成再保存存储配置")
                changed = new_data.root != self.data.root
                if changed and self.enabled:
                    raise StorageError(
                        "请先取消勾选暂停采集，再更换目录；旧资料原样保留"
                    )
                if changed and new_data.enabled():
                    raise StorageError(
                        "目标库本身已启用采集；请选择已暂停的库或新的专用目录"
                    )
                # No data creation, migration, clearing or pruning during config.
                persist()
                self.data = new_data
                self.config_error = None
                self.epoch += 1
                if changed:
                    self.status = "已选择新语料目录；旧资料保留，需显式重新启用采集"
                else:
                    self.status = "存储策略已保存；不在保存时删除资料"

    def enable(self, value):
        if self.config_error and value:
            raise StorageError("存储配置无效，请在语料存储页更正")
        with self.toggle_lock:
            with self.lock:
                # First revoke in-memory acceptance; do not expose stale buffered audio.
                self.enabled = False
                self.epoch += 1
                self.active.clear()
            self.data.set_enabled(value)
            with self.lock:
                self.enabled = value
                self.status = (
                    "采集已启用（仅主动听写）"
                    if value
                    else "采集已暂停；已保存样本保留"
                )

    def begin(self, session):
        with self.lock:
            if self.enabled and not self.closed:
                # Superseded, non-normal sessions are discarded. A previous
                # explicitly ended session can still be draining in the ASR queue.
                self.active = {
                    k: r
                    for k, r in self.active.items()
                    if (getattr(r[2], "training_ended", False)
                        or getattr(r[2], "finish_enqueued", False))
                    and not r[2].cancelled.is_set()
                }
                if len(self.active) >= 8:
                    self.status = "待收尾轮次过多，本次暂不采集"
                    return
                self.active[session.training_id] = [self.epoch, 0, session, []]

    def offer(
        self,
        session,
        pcm,
        trim,
        raw,
        local="",
        candidate="",
        delivery="sent",
        polish="not_collected",
        *,
        segment_index=None,
    ):
        with self.lock:
            rec = self.active.get(session.training_id)
            if not self.enabled or not rec or session.cancelled.is_set() or self.closed:
                return
            if type(trim) is not int or trim < 0 or trim % 2 or trim >= len(pcm):
                return
            pcm = pcm[trim:]
            if not 4800 <= len(pcm) <= MAX_SEGMENT_BYTES or delivery not in (
                "sent",
                "saved",
                "uncertain",
            ):
                return
            if (
                rec[1] + len(pcm) > MAX_SESSION_BYTES
                or sum(r[1] for r in self.active.values()) + len(pcm)
                > MAX_WAITING_BYTES
            ):
                self.status = "本次连续听写达到采集内存上限；后续片段未留存"
                return
            rec[1] += len(pcm)
            rec[3].append(
                (
                    dict(
                        session_id=session.training_id,
                        session_started_at=session.training_started_at,
                        raw=raw,
                        after_rules="",
                        candidate="",
                        delivered="",
                        delivery="saved" if delivery == "uncertain" else delivery,
                        delivery_outcome=delivery,
                        polish_status="not_collected",
                        segment_index=segment_index,
                        preroll_trimmed_ms=trim * 1000 // 32000,
                    ),
                    pcm,
                )
            )

    def finalize_delivery(self, session, state):
        """Update only buffered, opt-in raw pieces before normal session finish.
        XTest attempted/unknown is never represented as a confirmed send."""
        with self.lock:
            rec = self.active.get(session.training_id)
            if not rec or session.cancelled.is_set() or not self.enabled:
                return
            if state not in ("sent", "saved", "attempted", "uncertain"):
                return
            for info, _pcm in rec[3]:
                info["delivery"] = "sent" if state == "sent" else "saved"
                info["delivery_outcome"] = ("uncertain" if state in ("attempted", "uncertain")
                                            else info["delivery"])

    def cancel(self, session):
        with self.lock:
            self.active.pop(session.training_id, None)

    def finish(self, session):
        with self.lock:
            rec = self.active.pop(session.training_id, None)
            if not rec or not self.enabled or self.closed or session.cancelled.is_set():
                return
            if getattr(session, "mic_interrupted", False):
                self.status = "麦克风曾断开，本次音频未留存"
                return
            if not rec[3]:
                return
            if self.waiting + rec[1] > MAX_WAITING_BYTES or self.tasks.full():
                self.status = "后台保存队列已满；本次音频未留存"
                return
            self.waiting += rec[1]
            self.tasks.put_nowait(rec)

    def _valid(self, epoch, session):
        with self.lock:
            return (
                self.enabled
                and self.epoch == epoch
                and not self.closed
                and not session.cancelled.is_set()
            )

    def _run(self):
        next_maintenance = time.monotonic() + 30
        while True:
            try:
                rec = self.tasks.get(timeout=1)
            except queue.Empty:
                if self.closed:
                    return
                if time.monotonic() >= next_maintenance:
                    next_maintenance = time.monotonic() + 3600
                    with self.toggle_lock:
                        with self.lock:
                            idle = not self.active and not self.waiting
                        if idle and not self.config_error and self.data.db.exists():
                            try:
                                self.data.prune_expired()
                            except (OSError, StorageError, sqlite3.Error):
                                pass
                continue
            epoch, size, session, batch = rec
            try:
                saved = 0
                for info, pcm in batch:
                    if not self._valid(epoch, session):
                        break
                    if self.data.add(info, pcm, lambda: self._valid(epoch, session)):
                        saved += 1
                if self._valid(epoch, session):
                    self.status = f"最近一轮保存 {saved} 个片段，均待人工核对"
            except (
                StorageError,
                OSError,
                sqlite3.Error,
                subprocess.SubprocessError,
                RuntimeError,
                ImportError,
                ValueError,
                KeyError,
            ) as e:
                # Serialize opt-in changes with a capacity/permission error.
                with self.toggle_lock:
                    with self.lock:
                        pause = self.epoch == epoch
                        if pause:
                            self.enabled = False
                            self.epoch += 1
                            self.active.clear()
                            self.status = (
                                str(e)
                                if isinstance(e, StorageError)
                                else "保存失败；请检查磁盘和权限"
                            ) + "；采集已暂停"
                    if pause:
                        try:
                            self.data.set_enabled(False)
                        except (StorageError, OSError, sqlite3.Error):
                            pass

            finally:
                with self.lock:
                    self.waiting -= size
                self.tasks.task_done()

    def close(self):
        with self.lock:
            self.closed = True
            self.epoch += 1
            self.active.clear()
