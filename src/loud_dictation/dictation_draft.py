"""Track one paste in one accessible field. Never inspect surrounding text."""
from __future__ import annotations


class DraftRange:
    event = "object:text-changed"

    def __init__(self, field_id, text, generation):
        self.field_id = field_id
        self.expected = text
        self.generation = generation
        self.source = self.listener = None
        self.start = self.end = self.caret = None
        self.invalid = False
        self.observed = None

    @classmethod
    def watch(cls, field_id, text, generation):
        if not field_id:
            return None
        draft = cls(field_id, text, generation)
        try:
            from gi.repository import Atspi
            listener = Atspi.EventListener.new(draft._changed)
            if listener.register(cls.event):
                draft.listener = listener
                return draft
        except Exception:
            pass  # Accessibility is optional. Still allow the initial paste.
        return None

    def _changed(self, event, *_):
        if self.invalid:
            return
        source = event.source
        if not source or not source.app or (source.app.bus_name, source.path) != self.field_id:
            return
        if self.observed is not None:
            # Browsers can report a minimal diff (e.g. only a final period).
            # Replay changes confined to our own span, never read the field.
            pos = event.detail1 - self.start
            size = event.detail2
            value = self.observed
            if not 0 <= pos <= len(value) or size <= 0:
                self.invalid = True
            elif (event.type == "object:text-changed:delete" and pos + size <= len(value)
                  and event.any_data == value[pos:pos + size]):
                self.observed = value[:pos] + value[pos + size:]
            elif (event.type == "object:text-changed:insert" and isinstance(event.any_data, str)
                  and len(event.any_data) == size):
                self.observed = value[:pos] + event.any_data + value[pos:]
            else:
                self.invalid = True
            return
        # Only a single exact insertion is attributable to this draft. A
        # deletion, partial insertion or subsequent edit voids the range.
        if (self.source is not None or event.type != "object:text-changed:insert"
                or event.detail1 < 0 or event.detail2 != len(self.expected)
                or event.any_data != self.expected):
            self.invalid = True
            return
        self.source = source
        self.start = event.detail1
        self.end = self.start + event.detail2

    def select(self, valid, wait):
        if self.invalid or self.source is None or not valid():
            return False
        from gi.repository import Atspi
        if Atspi.Text.get_n_selections(self.source) != 0:
            return False
        self.caret = Atspi.Text.get_caret_offset(self.source)
        if (self.caret < 0 or self.invalid or not valid()
                or not Atspi.Text.add_selection(self.source, self.start, self.end)):
            return False
        # Chromium may acknowledge the request before the renderer applies it.
        return wait(self.selected, lambda: not self.invalid and valid(), 0.25)

    def selected(self):
        from gi.repository import Atspi
        if self.invalid or self.caret is None or Atspi.Text.get_n_selections(self.source) != 1:
            return False
        bounds = Atspi.Text.get_selection(self.source, 0)
        return bool(bounds and (bounds.start_offset, bounds.end_offset) == (self.start, self.end)
                    and not self.invalid)

    def close(self):
        self.invalid = True
        self.expected = ""
        self.observed = None
        self.source = None
        if self.listener is not None:
            try:
                self.listener.deregister(self.event)
            except Exception:
                pass
            self.listener = None
