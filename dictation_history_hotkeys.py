"""Exact recording/copy chords for X11 passive key polling; no key grabbing."""

from __future__ import annotations
import re

MODIFIERS = {
    "ctrl": ("Control_L", "Control_R"),
    "alt": ("Alt_L", "Alt_R"),
    "shift": ("Shift_L", "Shift_R"),
    "super": ("Super_L", "Super_R"),
}
ALIASES = {"control": "ctrl", "win": "super", "meta": "super"}
SPECIAL = {
    "space": "space",
    "tab": "Tab",
    "enter": "Return",
    "return": "Return",
    "home": "Home",
    "end": "End",
    "insert": "Insert",
    "delete": "Delete",
    "pageup": "Page_Up",
    "page_up": "Page_Up",
    "pagedown": "Page_Down",
    "page_down": "Page_Down",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "backspace": "BackSpace",
    "minus": "minus",
    "equal": "equal",
    "comma": "comma",
    "period": "period",
    "semicolon": "semicolon",
    "apostrophe": "apostrophe",
    "slash": "slash",
    "backslash": "backslash",
    "bracketleft": "bracketleft",
    "bracketright": "bracketright",
    "grave": "grave",
}
ORDER = ("ctrl", "alt", "shift", "super")
EMPTY = ("", "", "", "")


def migrate(values):
    if isinstance(values, (list, tuple)) and len(values) == 3:
        return tuple(values) + ("",)
    if isinstance(values, (list, tuple)) and len(values) == 4:
        return tuple(values)
    raise ValueError("请设置四个历史复制快捷键（可留空）")


def parse(text, record=False):
    if not isinstance(text, str) or len(text) > 80:
        raise ValueError("快捷键必须是短组合")
    if not text.strip():
        if record:
            raise ValueError("录音快捷键不能为空，可恢复 Ctrl+Alt")
        return "", ()
    parts = [ALIASES.get(s.strip().lower(), s.strip().lower()) for s in text.split("+")]
    if any(not p for p in parts) or len(set(parts)) != len(parts):
        raise ValueError("快捷键包含空键或重复键")
    mod = [x for x in ORDER if x in parts]
    normal = [x for x in parts if x not in MODIFIERS]
    if record and len(mod) >= 2 and not normal:
        return "+".join(x.capitalize() for x in mod), tuple(MODIFIERS[x] for x in mod)
    if not mod or len(normal) != 1:
        raise ValueError("使用修饰键加普通键；录音也支持 Ctrl+Alt 这样纯修饰键")
    key = normal[0]
    if key in ("esc", "escape"):
        raise ValueError("Esc 已用于取消听写")
    if re.fullmatch(r"f(?:[1-9]|1[0-9]|2[0-4])", key):
        primary = key.upper()
    elif len(key) == 1 and key.isascii() and key.isalnum():
        primary = key
    else:
        primary = SPECIAL.get(key)
    if not primary:
        raise ValueError("不支持的按键：" + key)
    if (
        mod == ["ctrl"]
        and key in ("c", "v", "x", "a", "z", "s", "w", "y")
        or mod == ["alt"]
        and primary in ("F4", "Tab")
    ):
        raise ValueError("该键是常用前台编辑或系统快捷键，请更换组合")
    canon = "+".join(
        [x.capitalize() for x in mod]
        + [
            key.upper()
            if len(key) == 1
            else primary.capitalize()
            if not primary.startswith("F")
            else primary
        ]
    )
    return canon, tuple(MODIFIERS[x] for x in mod) + ((primary,),)


def overlap(a, b):
    def subset(left, right):
        return all(any(x & y for y in left) for x in right)

    return bool(a and b and (subset(a, b) or subset(b, a)))


def resolve_groups(names, resolve, esc):
    groups = tuple(
        frozenset(filter(None, (resolve(k) for k in group))) for group in names
    )
    if any(not g for g in groups):
        raise ValueError("快捷键在当前键盘布局不可用")
    if any(esc in g for g in groups):
        raise ValueError("Esc 已用于取消听写")
    return groups


def validate(values, resolve, record_groups=(), esc=0):
    labels = []
    bindings = []
    record = tuple(frozenset(x) for x in record_groups)
    for i, value in enumerate(migrate(values)):
        label, names = parse(value)
        try:
            groups = resolve_groups(names, resolve, esc)
        except ValueError as exc:
            raise ValueError(f"第 {i + 1} 个复制键：{exc}") from None
        if overlap(groups, record):
            raise ValueError(f"第 {i + 1} 个复制键与录音快捷键冲突")
        if any(overlap(groups, other) for other in bindings):
            raise ValueError("复制快捷键不可重复或互相包含")
        labels.append(label)
        bindings.append(groups)
    return tuple(labels), tuple(bindings)


def validate_all(record, values, resolve, esc=0):
    label, names = parse(record, record=True)
    group = resolve_groups(names, resolve, esc)
    labels, bindings = validate(values, resolve, group, esc)
    release_only = all(name in tuple(MODIFIERS.values()) for name in names)
    return label, group, release_only, labels, bindings


class Chords:
    def __init__(self):
        self.configure(())

    def configure(self, bindings, release_only=()):
        self.bindings = bindings
        self.release_only = frozenset(release_only)
        self.latched = [False] * len(bindings)
        self.pending = [False] * len(bindings)
        self.release_required = True

    def feed(self, down):
        if self.release_required:
            if not down:
                self.release_required = False
            return []
        fire = []
        for index, groups in enumerate(self.bindings):
            if not groups:
                continue
            allowed = set().union(*groups)
            extra = bool(down - allowed)
            if self.latched[index]:
                if extra:
                    self.pending[index] = False
                if not (down & allowed):
                    if self.pending[index] and not extra:
                        fire.append(index)
                    self.latched[index] = self.pending[index] = False
                continue
            if all(down & g for g in groups):
                self.latched[index] = True
                if not extra:
                    if index in self.release_only:
                        self.pending[index] = True
                    else:
                        fire.append(index)
        return fire
