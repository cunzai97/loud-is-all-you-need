from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "loud_dictation"))

from companion.pack import (
    discover_pet_packs,
    load_pet_pack,
    look_direction_frame,
    normalize_companion_prefs,
    rgba_to_premultiplied_bgra,
)


def test_normalize_companion_prefs_bounds_and_safe_id():
    assert normalize_companion_prefs({"style": "bogus", "pet_id": "../evil", "size": 999}) == {
        "style": "auto",
        "pet_id": "dafeiyu",
        "size": 480,
        "edge_peek": True,
        "cursor_look": True,
        "pos_x": None,
        "pos_y": None,
    }
    cfg = normalize_companion_prefs({"style": "pet", "pet_id": "my-pet", "size": 40, "pos_x": "100", "pos_y": True})
    assert cfg["style"] == "pet"
    assert cfg["pet_id"] == "my-pet"
    assert cfg["size"] == 96
    assert cfg["pos_x"] == 100
    assert cfg["pos_y"] is None


def test_look_direction_frame_cardinal_clockwise():
    # Verified against DaFeiYu-codex-pet v2 spritesheet layout.
    assert look_direction_frame(0, -100) == (9, 0)    # up
    assert look_direction_frame(100, -100) == (9, 2)  # up-right
    assert look_direction_frame(100, 0) == (9, 4)     # right
    assert look_direction_frame(0, 100) == (10, 0)    # down
    assert look_direction_frame(-100, 0) == (10, 4)   # left


def test_rgba_to_premultiplied_bgra():
    # Semi-transparent pure red: R=255, G=0, B=0, A=128
    rgba = np.array([[[255, 0, 0, 128]]], dtype=np.uint8)
    bgra = rgba_to_premultiplied_bgra(rgba)
    assert bgra.shape == (1, 1, 4)
    assert int(bgra[0, 0, 0]) == 0    # B
    assert int(bgra[0, 0, 1]) == 0    # G
    assert 127 <= int(bgra[0, 0, 2]) <= 129  # premultiplied R
    assert int(bgra[0, 0, 3]) == 128  # A


def test_manifest_rejects_path_traversal(tmp_path):
    from companion.pack import _parse_manifest

    pet_dir = tmp_path / "evil"
    pet_dir.mkdir()
    (pet_dir / "pet.json").write_text(
        json.dumps({"name": "evil", "file": "../outside.png", "sprite_version": 1}),
        encoding="utf-8",
    )
    (tmp_path / "outside.png").write_bytes(b"fake")
    with pytest.raises(ValueError):
        _parse_manifest(pet_dir)
    assert all(p.pet_id != "evil" for p in discover_pet_packs((tmp_path,)))


def test_load_installed_dafeiyu_if_present():
    packs = discover_pet_packs()
    target = next((p for p in packs if p.pet_id == "dafeiyu"), None)
    if target is None:
        pytest.skip("dafeiyu local pack not installed")
    pack = load_pet_pack("dafeiyu", verify_sha256=True)
    assert pack.meta.name == "蓝色大肥鱼"
    assert pack.has_look_rows is True
    assert pack.frame_count(0) == 6
    assert pack.frame_count(9) == 8
    assert pack.frame_count(10) == 8
    assert pack.frame_origin(9, 4) == (4 * 192, 9 * 208)
