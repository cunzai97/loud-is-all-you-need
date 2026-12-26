"""Conservative X11 selection transactions for automatic dictation pastes.

The two selections are not interchangeable: Shift+Insert can use PRIMARY or
CLIPBOARD depending on the target application.  We only replace selections
whose contents can be restored as plain text.  A refusal never reads or
replaces rich/file/image data.  The user may still explicitly copy the result.
"""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
import time


PLAIN_TARGETS = frozenset({
    "UTF8_STRING", "TEXT", "STRING", "COMPOUND_TEXT", "text/plain",
    "text/plain;charset=utf-8", "text/plain;charset=iso-8859-1",
})
META_TARGETS = frozenset({"TARGETS", "MULTIPLE", "TIMESTAMP", "SAVE_TARGETS"})
MAX_TEXT_BYTES = 2 * 1024 * 1024
READ_TIMEOUT = 0.45


def plain_targets(names):
    names = frozenset(
        name.lower() if name.lower().startswith("text/plain;") else name
        for name in names
    )
    return bool(names & PLAIN_TARGETS) and names <= PLAIN_TARGETS | META_TARGETS


class ClipboardRefused(Exception):
    """An automatic paste was refused; no clipboard contents are in the error."""


@dataclass
class _Saved:
    owner: int
    text: str | None


@dataclass
class _Pending:
    lease: object
    text: str | None


class ClipboardGuard:
    """All operations run on the GUI thread; never read or log protected data."""
    def __init__(self, backend):
        self.backend = backend
        self.pending = {}
        self.generation = 0
        self.busy = False
        self.reason = ""

    def prepare(self, text, can_send=lambda: True):
        if self.busy:
            self.reason = "clipboard_busy"
            return False
        self.busy = True
        self.reason = "clipboard_unavailable"
        previous = self.pending
        generation = self.generation
        leases = {}
        claimed = {}
        committed = False
        try:
            # Take a server timestamp before inspection. X11 rejects a claim
            # older than an intervening selection change, even of the same owner.
            leases, timestamp = self.backend.new_leases(text)
            snapshots = {}
            deadline = time.monotonic() + READ_TIMEOUT
            for selection in self.backend.selections:
                owner = self.backend.owner(selection)
                prior = previous.get(selection)
                if prior and owner == prior.lease.xid:
                    snapshots[selection] = _Saved(owner, prior.text)
                else:
                    snapshots[selection] = self.backend.snapshot(selection, owner, deadline)
            if generation != self.generation or not can_send():
                self.reason = "intervening_input"
                return False

            # Only local X11 requests in this short critical section. In
            # particular, never ask another client for data under a server grab.
            with self.backend.atomic():
                if any(self.backend.owner(s) != saved.owner for s, saved in snapshots.items()):
                    self.reason = "clipboard_changed"
                    return False
                for selection, saved in snapshots.items():
                    lease = leases[selection]
                    # Include an attempted claim in rollback: an exception
                    # after XSetSelectionOwner must not lose the saved value.
                    claimed[selection] = _Pending(lease, saved.text)
                    if not self.backend.claim(selection, lease, timestamp):
                        self.reason = "clipboard_changed"
                        return False
                self.pending = claimed
                self.generation += 1
                committed = True
            for item in previous.values():
                try:
                    self.backend.discard(item.lease)
                except Exception:
                    pass
            self.reason = ""
            return True
        except ClipboardRefused as exc:
            self.reason = str(exc) or "clipboard_protected"
            return False
        except Exception:
            # Do not expose a clipboard payload (or an owner-supplied error).
            self.reason = "clipboard_unavailable"
            return False
        finally:
            if not committed:
                # Roll back any partial claim before discarding its lease.
                # Also restore the previous transaction where it still owns a
                # selection; never overwrite a newer external copy.
                self._finish(claimed)
                if generation == self.generation:
                    self.restore()
                for selection, lease in leases.items():
                    if selection not in claimed:
                        try:
                            self.backend.discard(lease)
                        except Exception:
                            pass
            self.busy = False

    def _finish(self, pending):
        # One selected owner per transaction, not text equality: a fresh copy
        # of the identical string still belongs to a different client window.
        stores = []
        for selection, item in pending.items():
            try:
                with self.backend.atomic():
                    token = None
                    if self.backend.owner(selection) == item.lease.xid:
                        token = self.backend.restore(selection, item.lease, item.text)
                if token:
                    stores.append((selection, token))
            except Exception:
                # If restoration failed, the adapter must keep the old plain
                # payload available on its still-owned lease, not leave the
                # temporary dictation payload as if it were the original.
                try:
                    self.backend.retain_original(selection, item.lease, item.text)
                except Exception:
                    pass
            finally:
                try:
                    self.backend.discard(item.lease)
                except Exception:
                    pass
        for selection, owner in stores:
            try:
                self.backend.persist(selection, owner)
            except Exception:
                pass  # The X11 owner already holds the restored text.

    def restore(self, generation=None):
        if generation is not None and generation != self.generation:
            return False
        saved, self.pending = self.pending, {}
        self.generation += 1
        self._finish(saved)
        return False

    def owns_pending(self):
        try:
            return bool(self.pending) and all(
                self.backend.owner(selection) == item.lease.xid
                for selection, item in self.pending.items())
        except Exception:
            return False


@dataclass
class _GtkLease:
    widget: object
    xid: int
    text: str
    retained: bool = False


class GtkX11Clipboard:
    """GTK3/X11 backend using unique invisible owner windows per selection.

    The native XDisplay accessor is used only for XGetSelectionOwner, on
    GTK's own connection; acquiring another connection under the short grab
    would deadlock. No synchronous external selection read or store under grab.
    """
    def __init__(self, Gtk, Gdk, GLib):
        import gi
        gi.require_version("GdkX11", "3.0")
        from gi.repository import GdkX11
        self.Gtk, self.Gdk, self.GLib, self.GdkX11 = Gtk, Gdk, GLib, GdkX11
        self.display = Gdk.Display.get_default()
        if not isinstance(self.display, GdkX11.X11Display):
            raise ClipboardRefused("clipboard_unavailable")
        self.selections = (Gdk.SELECTION_CLIPBOARD, Gdk.SELECTION_PRIMARY)
        self.clips = {s: Gtk.Clipboard.get(s) for s in self.selections}
        capsule_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        capsule_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        capsule_pointer.restype = ctypes.c_void_p
        gdk = ctypes.CDLL("libgdk-3.so.0")
        gdk.gdk_x11_display_get_xdisplay.argtypes = [ctypes.c_void_p]
        gdk.gdk_x11_display_get_xdisplay.restype = ctypes.c_void_p
        self.xdisplay = gdk.gdk_x11_display_get_xdisplay(
            capsule_pointer(self.display.__gpointer__, None))
        if not self.xdisplay:
            raise ClipboardRefused("clipboard_unavailable")
        self.x11 = ctypes.CDLL("libX11.so.6")
        self.x11.XGetSelectionOwner.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.x11.XGetSelectionOwner.restype = ctypes.c_ulong
        self.atoms = {s: GdkX11.x11_atom_to_xatom_for_display(self.display, s)
                      for s in self.selections}
        self.retained = []

    def owner(self, selection):
        return self.x11.XGetSelectionOwner(self.xdisplay, self.atoms[selection])

    @contextmanager
    def atomic(self):
        self.display.grab()
        try:
            yield
        finally:
            self.display.ungrab()
            self.display.flush()

    def _request(self, request, deadline, extract=lambda value: value):
        """A bounded GTK selection request; late callbacks are ignored."""
        remaining = int((deadline - time.monotonic()) * 1000)
        if remaining <= 0:
            raise ClipboardRefused("clipboard_unavailable")
        loop = self.GLib.MainLoop()
        result = []
        expired = False
        active = True

        def done(_clip, value, *_args):
            if active and not expired:
                # GtkSelectionData belongs to the callback. Extract Python
                # values before returning control to GTK.
                try:
                    result.append(extract(value))
                except Exception:
                    result.append(None)
                if loop.is_running():
                    loop.quit()

        def timeout():
            nonlocal expired
            expired = True
            if loop.is_running():
                loop.quit()
            return False

        timer = self.GLib.timeout_add(remaining, timeout)
        try:
            request(done)
            if not result and not expired:
                loop.run()
        finally:
            active = False
            if not expired:
                self.GLib.source_remove(timer)
        if expired or not result or result[0] is None:
            raise ClipboardRefused("clipboard_unavailable")
        return result[0]

    def snapshot(self, selection, owner, deadline):
        if not owner:
            return _Saved(0, None)
        clip = self.clips[selection]
        atom = self.Gdk.Atom.intern("TARGETS", False)

        def target_names(data):
            ok, targets = data.get_targets()
            return tuple(t.name() for t in targets) if ok else None

        targets = self._request(lambda cb: clip.request_contents(atom, cb, None),
                                deadline, target_names)
        if not plain_targets(targets):
            raise ClipboardRefused("clipboard_protected")
        if self.owner(selection) != owner:
            raise ClipboardRefused("clipboard_changed")
        text = self._request(lambda cb: clip.request_text(cb, None), deadline)
        if self.owner(selection) != owner:
            raise ClipboardRefused("clipboard_changed")
        if not isinstance(text, str) or "\x00" in text or len(text.encode("utf-8")) > MAX_TEXT_BYTES:
            raise ClipboardRefused("clipboard_protected")
        return _Saved(owner, text)

    def new_leases(self, text):
        # Release previously retained fallback owners only after they have
        # actually lost ownership. Destroying a foreign owner's window isn't
        # necessary; these widgets belong solely to this process.
        retained, self.retained = self.retained, []
        for selection, lease in retained:
            if self.owner(selection) == lease.xid:
                self.retained.append((selection, lease))
            else:
                lease.retained = False
                self.discard(lease)
        leases = {}
        try:
            for selection in self.selections:
                widget = self.Gtk.Invisible.new_for_screen(self.display.get_default_screen())
                widget.realize()
                lease = _GtkLease(widget, widget.get_window().get_xid(), text)
                leases[selection] = lease
                entries = [self.Gtk.TargetEntry.new(target, 0, i)
                           for i, target in enumerate(sorted(PLAIN_TARGETS))]
                self.Gtk.selection_add_targets(widget, selection, entries)

                def get_text(_widget, data, _info, _time, current=lease):
                    data.set_text(current.text, -1)

                widget.connect("selection-get", get_text)
            timestamp = self.GdkX11.x11_get_server_time(
                next(iter(leases.values())).widget.get_window())
            return leases, timestamp
        except Exception:
            for lease in leases.values():
                self.discard(lease)
            raise

    def claim(self, selection, lease, timestamp):
        # Verify the ownership, not simply GTK's return value.
        self.Gtk.selection_owner_set_for_display(
            self.display, lease.widget, selection, timestamp)
        return self.owner(selection) == lease.xid

    def restore(self, selection, lease, text):
        if text is None:
            # The original had no owner. Destroying our unique window releases
            # only *our* ownership, never selection acquired by another client.
            return None
        # Update the fallback payload first, before attempting to transfer
        # ownership to GTK's standard clipboard owner.
        lease.text = text
        self.clips[selection].set_text(text, -1)
        owner = self.owner(selection)
        if owner == lease.xid:
            self.retain_original(selection, lease, text)
            return None
        return owner

    def retain_original(self, selection, lease, text):
        if text is not None:
            # Editing the private owner payload itself cannot seize someone
            # else's selection, even if querying the server failed.
            lease.text = text
            try:
                still_ours = self.owner(selection) == lease.xid
            except Exception:
                still_ours = True  # keep the window until a later check
            if still_ours:
                lease.retained = True
                if not any(item is lease for _, item in self.retained):
                    self.retained.append((selection, lease))

    def discard(self, lease):
        if not lease.retained:
            lease.widget.destroy()

    def persist(self, selection, owner):
        # Clipboard managers use a separate client. Never wait for them
        # while holding the server grab, or when the selection has changed.
        if selection == self.Gdk.SELECTION_CLIPBOARD and self.owner(selection) == owner:
            self.clips[selection].store()
