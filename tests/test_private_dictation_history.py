"""Private append never truncates existing history or changes a redirected target."""
import os
from pathlib import Path
import stat

import pytest

from dictation_polish import _open_private_append


def mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def test_creates_0600_even_with_umask_zero(tmp_path):
    dst = tmp_path / "record"
    prev = os.umask(0)
    try:
        with _open_private_append(dst) as f:
            f.write("first\n")
            assert mode(dst) == 0o600
    finally:
        os.umask(prev)
    assert dst.read_text() == "first\n"


def test_restricts_existing_file_without_read_or_truncate(tmp_path):
    dst = tmp_path / "record"
    original = b"\xe5\x85\x88\n"
    dst.write_bytes(original)
    dst.chmod(0o664)
    with _open_private_append(dst, create=False):
        pass
    assert dst.read_bytes() == original and mode(dst) == 0o600
    with _open_private_append(dst) as f:
        f.write("new\n")
    assert dst.read_bytes() == original + b"new\n"


@pytest.mark.parametrize("link", ["symlink", "hardlink", "directory", "fifo"])
def test_rejects_unexpected_target_without_modifying_real_file(tmp_path, link):
    src, dst = tmp_path / "untouched", tmp_path / "record"
    src.write_text("same")
    src.chmod(0o640)
    if link == "symlink":
        dst.symlink_to(src)
    elif link == "hardlink":
        os.link(src, dst)
    elif link == "directory":
        dst.mkdir()
    else:
        os.mkfifo(dst)
    with pytest.raises(OSError):
        _open_private_append(dst)
    assert src.read_text() == "same" and mode(src) == 0o640


def test_no_create_if_hardening_only(tmp_path):
    with pytest.raises(FileNotFoundError):
        _open_private_append(tmp_path / "not-yet-created", create=False)
    assert not list(Path(tmp_path).iterdir())


def test_linked_logs_directory_but_never_a_linked_file(tmp_path, monkeypatch):
    import dictation_polish as polish
    root = tmp_path / "checkout"
    logs = tmp_path / "existing-logs"
    root.mkdir()
    logs.mkdir()
    (root / "logs").symlink_to(logs, target_is_directory=True)
    monkeypatch.setattr(polish, "ROOT_DIR", root)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    history = logs / "dictation_history.jsonl"
    history.write_text("existing\n")
    polish.append_history("raw", "local", "final", "off", 0, persist_enabled=True)
    assert history.read_text().startswith("existing\n{")
    assert mode(history) == 0o600
    other = logs / "untouched"
    history.rename(other)
    history.symlink_to(other)
    before = other.read_bytes()
    polish.append_history("test", "test", "test", "off", 0, persist_enabled=True)
    assert other.read_bytes() == before
