"""Portable device/config mapping and corpus switching. All hardware and disk fixtures synthetic."""

from unittest.mock import Mock
import pytest

import dictation_devices as hw
import dictation_training_data as d


def amd_fixture(sysroot, name, bdf, minor, uid, arch=110000):
    dev = sysroot / "devices" / bdf
    dev.mkdir(parents=True)
    for k, v in {
        "vendor": "0x1002",
        "mem_info_vram_total": str(24 * hw.MIB * 1024),
        "mem_info_vram_used": str(4 * hw.MIB * 1024),
        "unique_id": f"{uid:016x}",
        "product_name": name,
    }.items():
        (dev / k).write_text(v)
    drm = sysroot / "class/drm"
    drm.mkdir(parents=True, exist_ok=True)
    card = drm / f"card{minor - 120}"
    card.mkdir()
    (card / "device").symlink_to(dev)
    render = drm / f"renderD{minor}"
    render.mkdir()
    (render / "device").symlink_to(dev)
    node = sysroot / "class/kfd/kfd/topology/nodes" / str(minor)
    node.mkdir(parents=True)
    _, bus, df = bdf.split(":")
    slot, fn = df.split(".")
    loc = int(bus, 16) * 256 + int(slot, 16) * 8 + int(fn)
    (node / "properties").write_text(
        f"simd_count 32\ndrm_render_minor {minor}\nlocation_id {loc}\ndomain 0\nunique_id {uid}\ngfx_target_version {arch}\n"
    )


def test_multigpu_stable_same_physical_visibility_policy_and_missing_tool(tmp_path):
    amd_fixture(tmp_path, "AMD A", "0000:05:00.0", 128, 1234)
    amd_fixture(tmp_path, "AMD B", "0000:07:00.0", 129, 5678)

    def runner(cmd, **kw):
        if cmd[0] != "nvidia-smi":
            raise FileNotFoundError()
        return "0, GPU-abcdef-1234, 00000000:06:00.0, NVIDIA A, 16384, 8000\n1, GPU-abcdfe-5678, 00000000:08:00.0, NVIDIA B, 24576, 10000\n"

    inv = hw.discover_devices(tmp_path, runner)
    assert len(inv) == 4
    amd = [g for g in inv if g.backend == "rocm"]
    assert {g.pci: g.selector for g in amd} == {
        "0000:05:00.0": "GPU-00000000000004d2",
        "0000:07:00.0": "GPU-000000000000162e",
    }
    assert len(hw.eligible("auto", {}, inv, {})) == 4
    cfg = {"order": "cuda_first", "cuda_id": "GPU-abcdef-1234", "rocm_id": amd[1].id}
    selected = hw.eligible(
        "auto",
        cfg,
        inv,
        {
            "CUDA_VISIBLE_DEVICES": "GPU-abcdef-1234",
            "ROCR_VISIBLE_DEVICES": amd[1].selector,
        },
    )
    assert [g.id for g in selected] == ["GPU-abcdef-1234", amd[1].id]
    assert not hw.eligible("cuda", {}, inv, {"CUDA_VISIBLE_DEVICES": ""})
    assert not hw.eligible(
        "rocm", {}, inv, {"ROCR_VISIBLE_DEVICES": "0"}
    )  # ambiguous multikfd index
    assert not hw.eligible("rocm", {"allow_rocm": False}, inv, {})

    def missing(*a, **k):
        raise FileNotFoundError()

    assert all(g.backend == "rocm" for g in hw.discover_devices(tmp_path, missing))


def test_proven_same_uuid_worker_env_and_cpu_mask(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    monkeypatch.delenv("DICTATION_CPU_THREADS", raising=False)
    g = hw.GPU("cuda", "GPU-abc", "0000:05:00.0", "test", 16000, 10000, "GPU-abc", 0)
    e = hw.worker_environment(
        "cuda",
        "/model",
        8765,
        "x",
        g,
        {"cpu_threads": 4},
        corpus_root="/dataset",
        corpus_mount="/",
    )
    assert (
        e["CUDA_VISIBLE_DEVICES"] == "GPU-abc"
        and e["DICTATION_GPU_ID"] == g.id
        and e["OMP_NUM_THREADS"] == "4"
    )
    assert e["DICTATION_CORPUS_ROOT"] == "/dataset"
    assert (
        hw.worker_environment("cpu", "/model", 8765, "x")["CUDA_VISIBLE_DEVICES"] == ""
    )
    with pytest.raises(RuntimeError):
        hw.worker_environment("cuda", "/model", 8765, "x")


def test_explicit_startup_cpu_does_not_get_overwritten():
    from dictation_settings import recording_settings

    defaults = {
        "silence_ms": 1200,
        "drain_ms": 450,
        "asr_idle_seconds": 60,
        "asr_device": "cpu",
        "locks": ("asr_device", "asr_idle_seconds"),
    }
    result = recording_settings(
        {"recording": {"asr_device": "cuda", "asr_idle_seconds": 999}}, defaults
    )
    assert result["asr_device"] == "cpu" and result["asr_idle_seconds"] == 60


def test_first_private_nested_directory_mount_and_relative_guard(tmp_path):
    root = tmp_path / "missing" / "nested" / "corpus"
    db = d.Dataset(root, mount=d.mount_for(tmp_path), reserve=0)
    assert not db.enabled() and not root.exists()
    db.set_enabled(True)
    assert root.stat().st_mode & 0o777 == 0o700 and db.enabled()
    with pytest.raises(d.StorageError):
        d.storage_options({"root": "relative"})
    bad = tmp_path / "symlink"
    bad.symlink_to(root.parent)
    with pytest.raises(d.StorageError):
        d.Dataset(bad / "other", mount=None, reserve=0).set_enabled(True)


def test_quota_impossible_plan_never_deletes_pending(tmp_path):
    db = d.Dataset(tmp_path / "corpus", mount=None, reserve=0)
    db.set_enabled(True)

    def pcm(n):
        return n.to_bytes(2, "little") * 5000

    def info(i):
        return dict(
            session_id=f"{i:032x}",
            session_started_at=1,
            preroll_trimmed_ms=0,
            raw="synthetic",
            delivery="sent",
        )

    a = db.add(info(1), pcm(1))
    b = db.add(info(2), pcm(2))
    db.review(b, "confirmed", "人确认", True)
    unknown = db.root / "keep"
    unknown.write_bytes(b"protected")
    db.limit = 1
    with pytest.raises(d.StorageError):
        with db.connect() as cx:
            db._room(cx, 0)
    assert (
        db.audio_path(a).exists()
        and db.audio_path(b).exists()
        and unknown.read_bytes() == b"protected"
    )
    assert db.list()[0]["id"] == a


def test_directory_switch_rejects_live_or_pending_preserves_files(tmp_path):
    old = d.Dataset(tmp_path / "old", mount=None, reserve=0)
    new = d.Dataset(tmp_path / "new", mount=None, reserve=0)
    collector = d.Collector(old)
    try:
        collector.enable(True)
        with pytest.raises(d.StorageError):
            collector.configure(new, Mock())
        collector.enable(False)
        persist = Mock()
        collector.waiting = 8
        with pytest.raises(d.StorageError):
            collector.configure(new, persist)
        assert (
            not persist.called
            and collector.data.root == old.root
            and not new.root.exists()
        )
        collector.waiting = 0
        collector.configure(new, persist)
        assert (
            persist.called
            and collector.data.root == new.root
            and not new.root.exists()
            and not collector.enabled
        )
        assert old.db.exists() and not old.enabled()
    finally:
        collector.close()


def test_real_gtk_device_and_storage_selection_save_only(tmp_path, monkeypatch):
    import time
    import dictation as app
    import dictation_device_ui as ui
    from dictation_settings import SettingsDialog

    if not app.Gtk.init_check()[0]:
        pytest.skip("isolated GTK display")
    inv = [
        hw.GPU(
            "cuda", "GPU-abcd", "0000:06:00.0", "NVIDIA", 16000, 10000, "GPU-abcd", 0
        )
    ]
    monkeypatch.setattr(ui, "discover_devices", lambda: inv)
    old = d.Dataset(tmp_path / "old", mount=None, reserve=0)
    collector = d.Collector(old)
    prefs = app.PrefsStore(tmp_path / "prefs.json")
    prefs.update_settings({"llm_polish": {"wait_ms": 5000}})
    defaults = dict(
        silence_ms=1200,
        drain_ms=450,
        asr_idle_seconds=60,
        asr_device="cpu",
        locks=("asr_device",),
        asr_model_path=str(tmp_path / "not-installed-model"),
        asr_model_locked=False,
    )
    dialog = SettingsDialog(None, prefs, defaults, corpus=collector)
    try:

        def run():
            until = time.monotonic() + 3
            while (
                dialog.device_page.cards["cuda"].get_model().iter_n_children(None) < 2
                and time.monotonic() < until
            ):
                while app.GLib.MainContext.default().iteration(False):
                    pass
                time.sleep(0.005)
            assert (
                dialog.device_page.cards["cuda"].get_model().iter_n_children(None) >= 2
            )
            dialog.device_page.cards["cuda"].set_active_id("GPU-abcd")
            dialog.device_page.order.set_active_id("cuda_first")
            dialog.device_page.rocm.set_active(False)
            assert not dialog.device.get_sensitive()
            dialog.corpus_storage.root.set_text(
                str(tmp_path / "new-parent" / "new-corpus")
            )
            dialog.corpus_storage.limit.set_value(10)
            return app.Gtk.ResponseType.OK

        monkeypatch.setattr(dialog, "run", run)
        assert dialog.edit()
        p = prefs.get()
        assert (
            p["device_policy"]["cuda_id"] == "GPU-abcd"
            and p["device_policy"]["order"] == "cuda_first"
        )
        assert p["device_policy"]["allow_rocm"] is False
        assert (
            p["corpus"]["root"] == str(tmp_path / "new-parent" / "new-corpus")
            and p["corpus"]["limit_gib"] == 10
        )
        assert not collector.data.root.exists() and not collector.enabled
        assert p["llm_polish"]["wait_ms"] == 5000
        # Missing default checkpoint must not prevent unrelated settings saving.
        assert "asr_model_path" not in p.get("recording", {})
    finally:
        dialog.destroy()
        collector.close()


def test_cuda_ordinals_are_not_smi_indices_no_implicit_mask_widening():
    # SMI reports GPU A at index 0 but physical PCI order starts at B.
    a = hw.GPU("cuda", "GPU-a", "0000:08:00.0", "A", 16000, 12000, "GPU-a", 0)
    b = hw.GPU("cuda", "GPU-b", "0000:06:00.0", "B", 16000, 9000, "GPU-b", 1)
    inv = [a, b]
    assert hw.eligible("cuda", {}, inv, {"CUDA_VISIBLE_DEVICES": "0"}) == []
    match = hw.eligible(
        "cuda",
        {},
        inv,
        {"CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
    )
    assert [g.id for g in match] == ["GPU-b"]
    assert not hw.eligible(
        "cuda",
        {},
        inv,
        {
            "CUDA_VISIBLE_DEVICES": "0",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "NVIDIA_VISIBLE_DEVICES": "GPU-a",
        },
    )
    assert [
        g.id for g in hw.eligible("cuda", {}, inv, {"CUDA_VISIBLE_DEVICES": "GPU-a"})
    ] == ["GPU-a"]
    assert not hw.eligible("cuda", {}, inv, {"CUDA_VISIBLE_DEVICES": "bogus,GPU-a"})
    assert not hw.eligible("cuda", {}, inv, {"CUDA_VISIBLE_DEVICES": "all"})
    assert len(hw.eligible("cuda", {}, inv, {"NVIDIA_VISIBLE_DEVICES": "all"})) == 2
    assert hw.eligible("cuda", {}, [a], {"CUDA_VISIBLE_DEVICES": "0"}) == [a]


def test_worker_attestation_uuid_object_bare_or_prefixed_and_mismatch():
    import uuid
    from types import SimpleNamespace as NS

    expected = "GPU-12345678-1234-5678-9abc-123456789abc"
    actual = uuid.UUID(expected.removeprefix("GPU-"))
    assert hw.attest_properties(expected, "0000:06:00.0", NS(uuid=actual))["attested"]
    assert hw.attest_properties(expected, "0000:06:00.0", NS(uuid=str(actual)))[
        "attested"
    ]
    assert hw.attest_properties(
        expected, "0000:06:00.0", NS(pci_bus_id="00000000:06:00.0")
    )["attested"]
    with pytest.raises(RuntimeError):
        hw.attest_properties(expected, "0000:06:00.0", NS(uuid=uuid.UUID(int=123)))
    with pytest.raises(RuntimeError):
        hw.attest_properties(
            expected, "0000:06:00.0", NS(pci_bus_id="00000000:08:00.0")
        )
    result = hw.attest_properties(expected, "0000:06:00.0", NS())
    assert result == {"attested": False, "actual_uuid": "", "actual_pci": ""}


def test_unmounted_external_path_never_infers_root_mount(monkeypatch):
    from pathlib import Path
    monkeypatch.setattr(d, "existing_ancestor", lambda path: Path("/"))
    monkeypatch.setattr(d.os.path, "ismount", lambda path: Path(path) == Path("/"))
    for path in ("/media/future/corpus", "/mnt/drive/corpus", "/run/media/disk/corpus"):
        with pytest.raises(d.StorageError, match="挂载"):
            d.storage_options({"root": path})
    assert d.storage_options({"root": "/home/user/.local/share/corpus"})["mount"] == "/"
