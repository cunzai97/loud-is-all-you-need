"""A short-lived passive Return grab on one focused X11 window, never root."""
from __future__ import annotations


class PreviewEnter:
    def __init__(self, focus):
        from Xlib import X, XK, display

        self.display = display.Display()
        try:
            if not focus or focus == self.display.screen().root.id or focus == X.PointerRoot:
                raise ValueError("no focused client")
            self.window = self.display.create_resource_object("window", focus)
            self.codes = {self.display.keysym_to_keycode(XK.string_to_keysym(name))
                          for name in ("Return", "KP_Enter")} - {0}
            if not self.codes or self.down():
                raise ValueError("Return unavailable")
            self.pressed = False
            self.armed = True
            errors = []
            for code in self.codes:
                for mask in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):
                    self.window.grab_key(code, mask, False, X.GrabModeAsync, X.GrabModeAsync,
                                         onerror=lambda *args: errors.append(True) or True)
            self.display.sync()
            if errors:
                raise RuntimeError("Return already reserved")
        except Exception:
            self.close()
            raise

    def down(self):
        keys = self.display.query_keymap()
        return any(keys[code >> 3] & (1 << (code & 7)) for code in self.codes)

    def poll(self, final):
        from Xlib import X

        if final and self.armed:
            # Drain presses that beat model completion before deciding which
            # text wins. Ungrabbing a passive key doesn't end an active grab.
            for code in self.codes:
                self.window.ungrab_key(code, X.AnyModifier, onerror=lambda *_: True)
            self.display.sync()
            self.armed = False
        while self.display.pending_events():
            event = self.display.next_event()
            if event.type == X.KeyPress and event.detail in self.codes:
                self.pressed = True
        return self.pressed

    def close(self):
        try:
            self.display.close()
        except Exception:
            pass
