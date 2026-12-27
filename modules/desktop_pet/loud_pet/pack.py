"""Universal pet.json v1/v2 spritesheet loader (PNG/WebP -> Cairo ARGB32)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


# Standard Codex / abpets row indices (v1 has rows 0..8, v2 adds 16 look directions on rows 9..10).
ROW_IDLE = 0
ROW_RUN_RIGHT = 1
ROW_RUN_LEFT = 2
ROW_WAVING = 3
ROW_JUMPING = 4
ROW_FAILED = 5
ROW_WAITING = 6
ROW_RUNNING = 7
ROW_REVIEW = 8
ROW_LOOK_START = 9

DEFAULT_FRAMES_V1 = (6, 8, 8, 4, 5, 8, 6, 6, 6)
DEFAULT_FRAMES_V2 = (6, 8, 8, 4, 5, 8, 6, 6, 6, 8, 8)
GRID_COLS = 8

DEFAULT_COMPANION_PREFS: dict[str, Any] = {
    "style": "auto",        # "auto" | "pet" | "orb"
    "pet_id": "dafeiyu",
    "size": 208,            # logical pet width in pixels (96..480)
    "edge_peek": True,
    "cursor_look": True,
    "pos_x": None,
    "pos_y": None,
}


def normalize_companion_prefs(raw: Any) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    style = data.get("style", "auto")
    if style not in ("auto", "pet", "orb"):
        style = "auto"
    pet_id = str(data.get("pet_id", "dafeiyu") or "dafeiyu").strip()
    if "/" in pet_id or "\\" in pet_id or pet_id in ("", ".", ".."):
        pet_id = "dafeiyu"
    try:
        size = min(480, max(96, int(data.get("size", 208))))
    except (TypeError, ValueError, OverflowError):
        size = 208

    def _opt_int(key: str) -> int | None:
        val = data.get(key)
        if val is None or isinstance(val, bool):
            return None
        try:
            return int(val)
        except (TypeError, ValueError, OverflowError):
            return None

    return {
        "style": style,
        "pet_id": pet_id,
        "size": size,
        "edge_peek": bool(data.get("edge_peek", True)),
        "cursor_look": bool(data.get("cursor_look", True)),
        "pos_x": _opt_int("pos_x"),
        "pos_y": _opt_int("pos_y"),
    }


def pets_dirs(extra_dirs: tuple[Path, ...] = ()) -> list[Path]:
    """Return candidate directories holding pet folders (never inside repo checkout)."""
    dirs = list(dict.fromkeys(path.expanduser() for path in extra_dirs))
    codex_pets = Path.home() / ".codex" / "pets"
    if codex_pets not in dirs:
        dirs.append(codex_pets)
    for extra in extra_dirs:
        p = Path(extra).expanduser()
        if p not in dirs:
            dirs.append(p)
    return dirs


@dataclass(frozen=True)
class PetMeta:
    pet_id: str
    name: str
    description: str
    sprite_version: int
    directory: Path
    spritesheet_path: Path
    cols: int
    rows: int
    cell_width: int
    cell_height: int
    frames_per_row: tuple[int, ...]
    expected_sha256: str = ""

    @property
    def has_look_rows(self) -> bool:
        return self.sprite_version >= 2 and self.rows >= 11 and len(self.frames_per_row) >= 11


def _parse_manifest(pet_dir: Path) -> PetMeta:
    manifest_path = pet_dir / "pet.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 pet.json：{pet_dir}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("pet.json 根节点必须是对象")

    rel_sheet = raw.get("file") or raw.get("spritesheetPath")
    if not isinstance(rel_sheet, str) or not rel_sheet.strip():
        raise ValueError("pet.json 缺少 file / spritesheetPath")
    base = pet_dir.resolve()
    sheet_path = (base / rel_sheet.strip()).resolve()
    if not sheet_path.is_relative_to(base):
        raise ValueError("spritesheet 路径越界")
    if not sheet_path.is_file():
        raise FileNotFoundError(f"找不到图集文件：{sheet_path.name}")

    version_raw = raw.get("sprite_version", raw.get("spriteVersionNumber", 1))
    try:
        version = int(version_raw)
    except (TypeError, ValueError):
        version = 1
    if version not in (1, 2):
        version = 2 if isinstance(raw.get("frames_per_row"), list) and len(raw["frames_per_row"]) >= 11 else 1

    raw_frames = raw.get("frames_per_row")
    if isinstance(raw_frames, list) and raw_frames:
        frames = tuple(max(1, min(GRID_COLS, int(x))) for x in raw_frames)
    else:
        frames = DEFAULT_FRAMES_V2 if version >= 2 else DEFAULT_FRAMES_V1
    rows = len(frames)

    cell_w = int(raw.get("cell_width") or 192)
    cell_h = int(raw.get("cell_height") or 208)
    if cell_w <= 0 or cell_h <= 0:
        raise ValueError("cell_width / cell_height 必须为正整数")

    pet_id = str(raw.get("id") or pet_dir.name).strip() or pet_dir.name
    name = str(raw.get("name") or raw.get("displayName") or pet_id).strip() or pet_id
    desc = str(raw.get("description") or "").strip()
    sha256 = str(raw.get("sha256") or "").strip().lower()

    return PetMeta(
        pet_id=pet_dir.name,
        name=name,
        description=desc,
        sprite_version=version,
        directory=base,
        spritesheet_path=sheet_path,
        cols=GRID_COLS,
        rows=rows,
        cell_width=cell_w,
        cell_height=cell_h,
        frames_per_row=frames,
        expected_sha256=sha256,
    )


def discover_pet_packs(extra_dirs: tuple[Path, ...] = ()) -> list[PetMeta]:
    """Scan local pet directories for valid pet.json manifests (no image decode)."""
    found: list[PetMeta] = []
    seen: set[str] = set()
    for root in pets_dirs(extra_dirs):
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name in seen:
                continue
            if not (entry / "pet.json").is_file():
                continue
            try:
                meta = _parse_manifest(entry)
            except Exception:
                continue
            seen.add(meta.pet_id)
            found.append(meta)
    return found


def rgba_to_premultiplied_bgra(rgba: np.ndarray) -> np.ndarray:
    """Convert HxWx4 uint8 RGBA image into premultiplied BGRA for Cairo ARGB32."""
    src = np.asarray(rgba, dtype=np.uint16)
    alpha = src[:, :, 3:4]
    out = np.empty(src.shape, dtype=np.uint8)
    out[:, :, 0] = ((src[:, :, 2:3] * alpha + 127) // 255).squeeze(axis=2)
    out[:, :, 1] = ((src[:, :, 1:2] * alpha + 127) // 255).squeeze(axis=2)
    out[:, :, 2] = ((src[:, :, 0:1] * alpha + 127) // 255).squeeze(axis=2)
    out[:, :, 3] = alpha.squeeze(axis=2).astype(np.uint8)
    return out


def look_direction_frame(dx: float, dy: float) -> tuple[int, int]:
    """Map cursor offset (screen coordinates, y down) to v2 16-direction (row, col).

    Verified against DaFeiYu-codex-pet v2 spritesheet:
      row 9 col 0 = straight UP (12 o'clock)
      row 9 col 4 = straight RIGHT (3 o'clock)
      row 10 col 0 = straight DOWN (6 o'clock)
      row 10 col 4 = straight LEFT (9 o'clock)
    """
    angle = (math.atan2(dx, -dy) + math.tau) % math.tau
    idx = int((angle / math.tau) * 16 + 0.5) % 16
    return ROW_LOOK_START + idx // GRID_COLS, idx % GRID_COLS


class PetPack:
    """Decoded spritesheet backed by a single premultiplied Cairo ImageSurface."""

    def __init__(self, meta: PetMeta, surface: Any, buffer: bytearray, mtime_ns: int) -> None:
        self.meta = meta
        self.surface = surface
        # Keep a strong reference: cairo.ImageSurface.create_for_data borrows the buffer.
        self._buffer = buffer
        self.mtime_ns = mtime_ns

    @property
    def has_look_rows(self) -> bool:
        return self.meta.has_look_rows

    def frame_count(self, row: int) -> int:
        if 0 <= row < len(self.meta.frames_per_row):
            return self.meta.frames_per_row[row]
        return 1

    def frame_origin(self, row: int, col: int) -> tuple[int, int]:
        safe_row = max(0, min(self.meta.rows - 1, row))
        safe_col = max(0, min(self.frame_count(safe_row) - 1, col))
        return safe_col * self.meta.cell_width, safe_row * self.meta.cell_height

    def draw_frame(
        self,
        context: Any,
        row: int,
        col: int,
        dest_x: float,
        dest_y: float,
        dest_w: float,
        dest_h: float,
    ) -> None:
        import cairo

        sx, sy = self.frame_origin(row, col)
        scale_x = dest_w / self.meta.cell_width
        scale_y = dest_h / self.meta.cell_height
        context.save()
        context.translate(dest_x, dest_y)
        context.scale(scale_x, scale_y)
        context.set_source_surface(self.surface, -sx, -sy)
        source = context.get_source()
        if hasattr(source, "set_filter"):
            source.set_filter(cairo.FILTER_BEST if max(scale_x, scale_y) > 1.05 else cairo.FILTER_GOOD)
        context.rectangle(0, 0, self.meta.cell_width, self.meta.cell_height)
        context.fill()
        context.restore()


def load_pet_pack(pet_id: str, extra_dirs: tuple[Path, ...] = (), *, verify_sha256: bool = True) -> PetPack:
    """Load and decode a pet spritesheet (PNG or WebP) by pet_id."""
    import cairo
    from PIL import Image

    meta: PetMeta | None = None
    for candidate in discover_pet_packs(extra_dirs):
        if candidate.pet_id == pet_id:
            meta = candidate
            break
    if meta is None:
        raise FileNotFoundError(f"未找到桌宠包：{pet_id}")

    raw_bytes = meta.spritesheet_path.read_bytes()
    if verify_sha256 and meta.expected_sha256:
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest != meta.expected_sha256:
            raise ValueError(f"桌宠图集校验值不匹配：{meta.pet_id}")

    with Image.open(meta.spritesheet_path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    height, width = rgba.shape[:2]
    expected_w = meta.cols * meta.cell_width
    expected_h = meta.rows * meta.cell_height
    if width != expected_w or height != expected_h:
        # Derive cell size if sheet matches grid dimensions cleanly.
        if width % meta.cols == 0 and height % meta.rows == 0 and width > 0 and height > 0:
            meta = PetMeta(
                pet_id=meta.pet_id,
                name=meta.name,
                description=meta.description,
                sprite_version=meta.sprite_version,
                directory=meta.directory,
                spritesheet_path=meta.spritesheet_path,
                cols=meta.cols,
                rows=meta.rows,
                cell_width=width // meta.cols,
                cell_height=height // meta.rows,
                frames_per_row=meta.frames_per_row,
                expected_sha256=meta.expected_sha256,
            )
        else:
            raise ValueError(f"图集尺寸不符合网格要求：{width}x{height} != {expected_w}x{expected_h}")

    bgra = rgba_to_premultiplied_bgra(rgba)
    buffer = bytearray(np.ascontiguousarray(bgra).tobytes())
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, width)
    if stride != width * 4:
        raise ValueError(f"不支持的行对齐 stride={stride}")
    surface = cairo.ImageSurface.create_for_data(buffer, cairo.FORMAT_ARGB32, width, height, stride)
    mtime_ns = meta.spritesheet_path.stat().st_mtime_ns
    return PetPack(meta, surface, buffer, mtime_ns)
