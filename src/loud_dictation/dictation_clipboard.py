"""Conservative X11 selection transactions for automatic dictation pastes.

The two selections are not interchangeable: Shift+Insert can use PRIMARY or
CLIPBOARD depending on the target application. By default both must be
restorable as plain text. Explicit paste-first mode replaces both on STOP
without requesting any of the previous owner's data.
"""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import time


PLAIN_TARGETS = frozenset({
    "UTF8_STRING", "TEXT", "STRING", "COMPOUND_TEXT", "text/plain",
    "text/plain;charset=utf-8", "text/plain;charset=iso-8859-1",
})
META_TARGETS = frozenset({"TARGETS", "MULTIPLE", "TIMESTAMP", "SAVE_TARGETS"})
MAX_TEXT_BYTES = 2 * 1024 * 1024
READ_TIMEOUT = 0.45
DELIVERY_TIMEOUT = 1.5
DELIVERY_QUIET = 0.18
PREFETCH_QUIET = 0.60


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
        self.dispatched = False
        self.restore_failed = False
        self.dispatched_at = 0.0
        self.persistent = False
        self.replaced = False

    def prepare(self, text, can_send=lambda: True, clients=None, persistent=False, *, replace=False):
        if replace and not persistent:
            raise ValueError("clipboard replacement requires one-shot persistent delivery")
        if self.busy:
            self.reason = "clipboard_busy"
            return False
        # A prior key dispatch may still cause a selection conversion. Do not
        # destroy its owner, restore its old value, or repurpose it until the
        # target's text request has been observed or the user resolves it.
        if self.dispatched and self.pending and not persistent:
            if self.restore_failed and self.any_owned():
                self.reason = "clipboard_restore_failed"
                return False
            if self.can_settle() or not self.any_owned():
                self.restore()
                if self.restore_failed:
                    return False
            else:
                self.reason = "clipboard_previous_unconfirmed"
                return False
        self.busy = True
        self.reason = "clipboard_unavailable"
        previous = self.pending
        previous_dispatched = self.dispatched
        generation = self.generation
        leases = {}
        claimed = {}
        committed = False
        try:
            # Take a server timestamp before inspection. X11 rejects a claim
            # older than an intervening selection change, even of the same owner.
            leases, timestamp = self.backend.new_leases(text)
            if clients:
                self.backend.bind_targets(list(leases.values()), clients, timestamp)
            snapshots = {}
            deadline = time.monotonic() + READ_TIMEOUT
            for selection in self.backend.selections:
                owner = self.backend.owner(selection)
                prior = previous.get(selection)
                if replace:
                    # Same semantics as an explicit copy. Retain the owner ID
                    # for race detection, never read the previous payload.
                    snapshots[selection] = _Saved(owner, text)
                elif prior and owner == prior.lease.xid:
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
                self.persistent = persistent
                self.replaced = replace
                self.dispatched = False
                self.dispatched_at = 0.0
                self.restore_failed = False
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
                if persistent:
                    # Batch mode never substitutes an older clipboard value
                    # automatically, even on a partial claim. Retain any
                    # newly acquired owner and its original snapshot for
                    # explicit recovery; the user can copy the saved draft.
                    retained = dict(self.pending)
                    acquired = False
                    for selection, lease in leases.items():
                        item = claimed.get(selection)
                        try:
                            owned = item is not None and self.backend.owner(selection) == lease.xid
                        except Exception:
                            owned = item is not None  # don't destroy an unknown owner
                        if owned:
                            prior = retained.get(selection)
                            if prior and prior.lease is not lease:
                                try:
                                    self.backend.discard(prior.lease)
                                except Exception:
                                    pass
                            retained[selection] = item
                            acquired = True
                        else:
                            try:
                                self.backend.discard(lease)
                            except Exception:
                                pass
                    if acquired:
                        self.pending = retained
                        self.generation += 1
                        self.persistent = True
                        self.replaced = self.replaced or replace
                        self.dispatched = previous_dispatched
                        self.restore_failed = False
                else:
                    # The older segmented workflow still rolls back an
                    # unattempted claim; X11 delivery may not have occurred.
                    failed = self._finish(claimed)
                    if generation == self.generation:
                        self.restore()
                    self._keep_unrestored(failed)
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
        failed = {}
        for selection, item in pending.items():
            try:
                with self.backend.atomic():
                    token = None
                    if self.backend.owner(selection) == item.lease.xid:
                        token = self.backend.restore(selection, item.lease, item.text)
                if token:
                    stores.append((selection, token))
            except Exception:
                # An earlier request may already be queued for this lease.
                # Never mutate its payload to the old clipboard text. Keep the
                # original snapshot separately and leave the lease alive for
                # an explicit retry if it still owns the selection.
                try:
                    if self.backend.owner(selection) == item.lease.xid:
                        failed[selection] = item
                except Exception:
                    failed[selection] = item
            finally:
                if selection not in failed:
                    try:
                        self.backend.discard(item.lease)
                    except Exception:
                        pass
        for selection, owner in stores:
            try:
                self.backend.persist(selection, owner)
            except Exception:
                pass  # The X11 owner already holds the restored text.
        return failed

    def _keep_unrestored(self, failed):
        if failed:
            self.pending.update(failed)
            self.dispatched = True
            self.restore_failed = True
            self.reason = "clipboard_restore_failed"

    def restore(self, generation=None):
        if generation is not None and generation != self.generation:
            return False
        was_persistent = self.persistent
        saved, self.pending = self.pending, {}
        self.generation += 1
        self.dispatched = False
        self.dispatched_at = 0.0
        self.restore_failed = False
        self.persistent = False
        self._keep_unrestored(self._finish(saved))
        if self.restore_failed:
            self.persistent = was_persistent
        return False

    def leave_current(self):
        """Exit a persistent session without restoring the old clipboard.

        Transfer only still-owned selections to GTK's regular clipboard
        owner using the *same* candidate. A clipboard manager can persist it
        after exit; a newer external owner is never acquired by this call.
        """
        if not self.persistent:
            return self.restore()
        saved, self.pending = self.pending, {}
        self.generation += 1
        self._finish({s: _Pending(item.lease, item.lease.text) for s, item in saved.items()})
        self.persistent = False
        self.dispatched = False
        self.restore_failed = False
        return False

    def owns_pending(self):
        try:
            return bool(self.pending) and all(
                self.backend.owner(selection) == item.lease.xid
                for selection, item in self.pending.items())
        except Exception:
            return False

    def any_owned(self):
        try:
            return any(self.backend.owner(selection) == item.lease.xid
                       for selection, item in self.pending.items())
        except Exception:
            return True  # unknown is not proof that our selection disappeared

    def target_clients(self, target, focus=0):
        return self.backend.target_clients(target, focus)

    def verify_and_arm(self, text, clients, can_send=lambda: True):
        """Round-trip the candidate before dispatch, not just its owner XID."""
        if self.busy or not self.owns_pending() or not clients:
            self.reason = "clipboard_target_unverifiable"
            return False
        self.busy = True
        generation = self.generation
        try:
            deadline = time.monotonic() + READ_TIMEOUT
            for selection, item in self.pending.items():
                if not self.backend.verify_payload(selection, item.lease, text, deadline):
                    self.reason = "clipboard_payload_unverified"
                    return False
            if generation != self.generation or not can_send() or not self.owns_pending():
                self.reason = "clipboard_changed"
                return False
            self.backend.arm([item.lease for item in self.pending.values()], clients)
            self.reason = ""
            return True
        except Exception:
            self.reason = "clipboard_payload_unverified"
            return False
        finally:
            self.busy = False

    def verify_persistent(self, text, can_send=lambda: True):
        """Batch STOP path: prove the current payload without XRes inference.

        The exact data is retained until the user copies another value or
        explicitly restores the prior clipboard. No time-based restoration and
        no receiver acknowledgment is required for subsequent independent
        recording sessions.
        """
        if self.busy or not self.persistent or not self.owns_pending():
            self.reason = "clipboard_payload_unverified"
            return False
        self.busy = True
        generation = self.generation
        try:
            deadline = time.monotonic() + READ_TIMEOUT
            for selection, item in self.pending.items():
                if not self.backend.verify_payload(selection, item.lease, text, deadline):
                    self.reason = "clipboard_payload_unverified"
                    return False
            if generation != self.generation or not can_send() or not self.owns_pending():
                self.reason = "clipboard_changed"
                return False
            self.reason = ""
            return True
        except Exception:
            self.reason = "clipboard_payload_unverified"
            return False
        finally:
            self.busy = False

    def mark_dispatched(self):
        # After this point we cannot know whether a failed XTest call delivered
        # a partial chord, so no blind retry or timed rollback is permitted.
        self.dispatched = True
        self.dispatched_at = time.monotonic()

    def can_settle(self):
        if self.restore_failed or not self.dispatched or not self.pending:
            return False
        latest = max((getattr(item.lease, "read_at", 0.0)
                      for item in self.pending.values()), default=0.0)
        now = time.monotonic()
        post = any(getattr(item.lease, "read_after_dispatch", False)
                   for item in self.pending.values())
        # A clipboard-monitored app may cache the correct candidate before
        # the paste shortcut. That is genuine payload receipt, but not evidence
        # of a post-key conversion. Give it a longer grace *after* dispatch.
        return (latest > 0 and now - latest >= DELIVERY_QUIET
                and (post or now - self.dispatched_at >= PREFETCH_QUIET))

    def wait_consumed(self):
        try:
            return bool(self.backend.wait_delivery(self.can_settle, lambda: self.any_owned() or any(
                getattr(item.lease, "read_at", 0.0) > 0 for item in self.pending.values()),
                                                   DELIVERY_TIMEOUT))
        except Exception:
            return False

    def wait_for_enter(self, valid, inserted, timeout=DELIVERY_TIMEOUT):
        """Watch only this persistent paste. Never change restoration evidence."""
        leases = [item.lease for item in self.pending.values()]
        if not self.persistent or not self.dispatched or not leases:
            return False

        def ready():
            latest = max(lease.direct_read_at for lease in leases)
            return bool(latest and time.monotonic() - latest >= DELIVERY_QUIET and inserted())

        try:
            for lease in leases:
                lease.waiting_for_enter = True
            return bool(self.backend.wait_delivery(ready, valid, timeout))
        except Exception:
            return False
        finally:
            for lease in leases:
                lease.waiting_for_enter = False

    def settle_late(self, generation):
        """Called only on the UI thread; stale generations never touch clipboard."""
        if generation != self.generation or not self.dispatched:
            return False
        if self.can_settle() or not self.any_owned():
            self.restore(generation)
            return False
        return True

    def receipt_counts(self):
        return {key: sum(getattr(item.lease, key, 0) for item in self.pending.values())
                for key in ("client_reads", "process_reads", "prefetch_reads", "post_reads",
                            "foreign_reads", "unclassified_reads")}


@dataclass
class _GtkLease:
    widget: object
    xid: int
    text: str
    clients: object = ()
    claim_time: int = 0
    dispatch_time: int = 0
    read_at: float = 0.0
    read_after_dispatch: bool = False
    client_reads: int = 0
    process_reads: int = 0
    prefetch_reads: int = 0
    post_reads: int = 0
    foreign_reads: int = 0
    unclassified_reads: int = 0
    request_evidence: tuple | None = None
    waiting_for_enter: bool = False
    direct_read_at: float = 0.0
    enter_probe: tuple | None = None


class _XResClient(ctypes.Structure):
    _fields_ = [("resource_base", ctypes.c_ulong), ("resource_mask", ctypes.c_ulong)]


class _XResIdSpec(ctypes.Structure):
    _fields_ = [("client", ctypes.c_ulong), ("mask", ctypes.c_uint)]


class _XResIdValue(ctypes.Structure):
    _fields_ = [("spec", _XResIdSpec), ("length", ctypes.c_long),
                ("value", ctypes.c_void_p)]


@dataclass(frozen=True)
class _TargetIdentity:
    ranges: tuple
    processes: tuple
    manager_ranges: tuple = ()
    manager_pid: int = 0


def _proc_record(pid, proc_root=Path("/proc")):
    """Only process identity, not cmdline, environment, files or app texts."""
    try:
        if type(pid) is not int or pid <= 1:
            return None
        p = proc_root / str(pid)
        if p.stat().st_uid != os.getuid():
            return None
        fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
        return pid, int(fields[1]), int(fields[19])  # pid, ppid, starttime
    except (OSError, IndexError, ValueError):
        return None


def _process_related(pid, roots, proc_root=Path("/proc")):
    """Prove the same live process or descent from it; not a shared ancestor."""
    seen = set()
    record = _proc_record(pid, proc_root)
    for _ in range(24):
        if not record or record[0] in seen:
            return False
        current, parent, birth = record
        if (current, birth) in roots:
            return True
        seen.add(current)
        next_record = _proc_record(parent, proc_root)
        if not next_record or next_record[2] > birth:
            return False
        record = next_record
    return False


def _belongs(xid, clients):
    return bool(xid) and any((int(xid) & ~mask) == base for base, mask in clients)


def _time_after(request_time, dispatch_time):
    # X11 Time is an unsigned 32-bit server clock, not wall time.
    return bool(request_time and dispatch_time
                and ((int(request_time) - int(dispatch_time)) & 0xffffffff) < 0x80000000)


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
        self.x11.XFree.argtypes = [ctypes.c_void_p]
        self.x11.XFree.restype = ctypes.c_int
        # XRes maps a requestor's XID to the server-assigned client resource
        # range. A clipboard manager or our own readback has a different range.
        try:
            self.xres = ctypes.CDLL("libXRes.so.1")
            self.xres.XResQueryExtension.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                                    ctypes.POINTER(ctypes.c_int)]
            self.xres.XResQueryExtension.restype = ctypes.c_int
            self.xres.XResQueryClients.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                                  ctypes.POINTER(ctypes.POINTER(_XResClient))]
            self.xres.XResQueryClients.restype = ctypes.c_int
        except (OSError, AttributeError):
            self.xres = None
        self.xres_pid = False
        if self.xres:
            try:
                self.xres.XResQueryVersion.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                                      ctypes.POINTER(ctypes.c_int)]
                self.xres.XResQueryVersion.restype = ctypes.c_int
                major, minor = ctypes.c_int(), ctypes.c_int()
                if self.xres.XResQueryVersion(self.xdisplay, ctypes.byref(major), ctypes.byref(minor)):
                    self.xres_pid = (major.value, minor.value) >= (1, 2)
                self.xres.XResQueryClientIds.argtypes = [ctypes.c_void_p, ctypes.c_long,
                                                        ctypes.POINTER(_XResIdSpec),
                                                        ctypes.POINTER(ctypes.c_long),
                                                        ctypes.POINTER(ctypes.POINTER(_XResIdValue))]
                self.xres.XResQueryClientIds.restype = ctypes.c_int
                self.xres.XResGetClientPid.argtypes = [ctypes.POINTER(_XResIdValue)]
                self.xres.XResGetClientPid.restype = ctypes.c_int
                self.xres.XResClientIdsDestroy.argtypes = [ctypes.c_long,
                                                          ctypes.POINTER(_XResIdValue)]
                self.xres.XResClientIdsDestroy.restype = None
            except (OSError, AttributeError):
                self.xres_pid = False
        self.atoms = {s: GdkX11.x11_atom_to_xatom_for_display(self.display, s)
                      for s in self.selections}
        self.manager_atom = GdkX11.x11_atom_to_xatom_for_display(
            self.display, Gdk.Atom.intern("CLIPBOARD_MANAGER", False))

    def owner(self, selection):
        return self.x11.XGetSelectionOwner(self.xdisplay, self.atoms[selection])

    def target_clients(self, target, focus=0):
        if not self.xres or not target:
            return ()
        event, error = ctypes.c_int(), ctypes.c_int()
        if not self.xres.XResQueryExtension(self.xdisplay, ctypes.byref(event), ctypes.byref(error)):
            return ()
        count = ctypes.c_int()
        entries = ctypes.POINTER(_XResClient)()
        try:
            if not self.xres.XResQueryClients(self.xdisplay, ctypes.byref(count), ctypes.byref(entries)):
                return ()
            if not (entries and 0 < count.value <= 65536):
                return ()
            ranges = tuple((int(entries[i].resource_base), int(entries[i].resource_mask))
                           for i in range(count.value))
            # The actively focused client and its top-level may be different
            # connections (e.g. embedded editors). Never accept unrelated ones.
            if not _belongs(target, ranges):
                return ()
            selected = tuple(r for r in ranges
                             if _belongs(target, (r,)) or _belongs(focus, (r,)))
            pids = {self._client_pid(xid) for xid in (target, focus) if xid}
            births = []
            for pid in pids:
                record = _proc_record(pid)
                if record and pid != os.getpid():
                    births.append((pid, record[2]))
            manager = self.x11.XGetSelectionOwner(self.xdisplay, self.manager_atom)
            manager_ranges = tuple(r for r in ranges if _belongs(manager, (r,)))
            return _TargetIdentity(selected, tuple(sorted(births)), manager_ranges,
                                   self._client_pid(manager))
        finally:
            if entries:
                self.x11.XFree(entries)

    def _client_pid(self, xid):
        if not self.xres_pid or not xid:
            return 0
        spec = _XResIdSpec(int(xid), 2)  # XRES_CLIENT_ID_PID_MASK
        count = ctypes.c_long()
        values = ctypes.POINTER(_XResIdValue)()
        try:
            status = self.xres.XResQueryClientIds(self.xdisplay, 1, ctypes.byref(spec),
                                                 ctypes.byref(count), ctypes.byref(values))
            if status != 0 or not values or not 0 < count.value <= 64:
                return 0
            pids = {self.xres.XResGetClientPid(ctypes.byref(values[i]))
                    for i in range(count.value) if values[i].spec.mask & 2}
            return next(iter(pids)) if len(pids) == 1 and min(pids) > 1 else 0
        except Exception:
            return 0
        finally:
            if values:
                self.xres.XResClientIdsDestroy(count.value, values)

    def _request_kind(self, xid, clients):
        if not isinstance(clients, _TargetIdentity):
            return "client" if _belongs(xid, clients) else ""
        direct = _belongs(xid, clients.ranges)
        if _belongs(xid, clients.manager_ranges) and not direct:
            return ""
        pid = self._client_pid(xid)
        if pid == os.getpid() or (pid and pid == clients.manager_pid and not direct):
            return ""
        if direct:
            # When independent PID metadata is present, do not accept a reused
            # X client resource range belonging to a different process.
            if pid and clients.processes and not _process_related(pid, clients.processes):
                return ""
            return "client"
        return "process" if clients.processes and _process_related(pid, clients.processes) else ""

    def bind_targets(self, leases, clients, timestamp):
        for lease in leases:
            lease.clients = clients
            lease.claim_time = timestamp

    def verify_payload(self, selection, lease, text, deadline):
        if self.owner(selection) != lease.xid:
            return False
        clip = self.clips[selection]
        value = self._request(lambda cb: clip.request_text(cb, None), deadline)
        return value == text and self.owner(selection) == lease.xid

    def arm(self, leases, clients):
        stamp = self.GdkX11.x11_get_server_time(leases[0].widget.get_window())
        if not stamp:
            raise ClipboardRefused("clipboard_target_unverifiable")
        for lease in leases:
            lease.clients = clients
            if not lease.claim_time:
                lease.claim_time = stamp
            lease.dispatch_time = stamp

    def wait_delivery(self, ready, still_owned, timeout):
        loop = self.GLib.MainLoop()
        expires = time.monotonic() + timeout
        result = [False]
        stopped = [False]

        def poll():
            try:
                if ready():
                    result[0] = True
                elif still_owned() and time.monotonic() < expires:
                    return True
            except Exception:
                # An accessible target may disappear during a selection
                # request. Always quit the nested loop on a failed probe.
                result[0] = False
            stopped[0] = True
            if loop.is_running():
                loop.quit()
            return False

        if not poll():
            return result[0]
        timer = self.GLib.timeout_add(20, poll)
        try:
            loop.run()
        finally:
            if not stopped[0]:
                self.GLib.source_remove(timer)
        return result[0]

    @staticmethod
    def _xid(window):
        if isinstance(window, int):
            return window
        return int(window.get_xid()) if window and hasattr(window, "get_xid") else 0

    def _selection_request(self, event):
        if not event or event.type != self.Gdk.EventType.SELECTION_REQUEST:
            return None
        # The widget signal supplies EventSelection directly; get_current_event
        # may instead supply the Gdk.Event union.
        request = event if hasattr(event, "requestor") else event.selection
        return self._xid(request.window), self._xid(request.requestor), int(request.time)

    def _note_request(self, lease, event):
        try:
            evidence = self._selection_request(event)
        except Exception:
            evidence = None
        lease.request_evidence = evidence

        def clear():
            if lease.request_evidence is evidence:
                lease.request_evidence = None
            return False

        # Gtk's default handler performs the conversion synchronously; do not
        # leave the pre-handler evidence around for a future selection request.
        self.GLib.idle_add(clear)
        return False

    def _observe_read(self, lease, data, request_time, delivered):
        # Gtk emits selection-get while handling the actual GDK selection
        # request. Only a successful plain-text conversion from the expected
        # target client, after arming, counts. Internal readbacks, TARGETS,
        # clipboard managers or missing event metadata are not acknowledgments.
        if not delivered or not lease.clients:
            return
        try:
            event = self.Gtk.get_current_event()
            evidence = self._selection_request(event) if event else lease.request_evidence
            if not evidence:
                lease.unclassified_reads += 1
                return
            owner, requestor, timestamp = evidence
            if owner != lease.xid:
                return
            target = data.get_target().name()
            if not plain_targets((target,)):
                return
            # Chromium uses X11 CurrentTime (0). Only accept a direct target
            # request observed during the post-key wait, never a helper,
            # manager or prefetch. Leave normal clipboard restoration strict.
            if lease.waiting_for_enter and lease.dispatch_time:
                kind = self._request_kind(requestor, lease.clients)
                lease.enter_probe = (timestamp, request_time, lease.dispatch_time, kind, target)
                if (timestamp == request_time
                        and (timestamp == 0 or _time_after(timestamp, lease.dispatch_time))
                        and kind == "client"):
                    lease.direct_read_at = time.monotonic()
            if (timestamp != request_time
                    or not _time_after(timestamp, lease.claim_time or lease.dispatch_time)):
                lease.unclassified_reads += 1
                return
            kind = self._request_kind(requestor, lease.clients)
            if not kind:
                lease.foreign_reads += 1
                return
            if kind == "client":
                lease.client_reads += 1
            else:
                lease.process_reads += 1
            if _time_after(timestamp, lease.dispatch_time):
                lease.read_after_dispatch = True
                lease.post_reads += 1
            else:
                lease.prefetch_reads += 1
            lease.read_at = time.monotonic()
        except Exception:
            # An unverifiable event must never authorize restoration.
            pass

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
                    delivered = data.set_text(current.text, -1)
                    self._observe_read(current, data, _time, delivered)

                widget.connect("selection-request-event",
                               lambda _widget, event, current=lease: self._note_request(current, event))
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
        # Transfer ownership. The old window must keep serving the SAME bytes
        # to requests already queued for it; changing lease.text here could
        # make a late conversion return the original clipboard URL.
        self.clips[selection].set_text(text, -1)
        owner = self.owner(selection)
        if owner == lease.xid or not owner:
            raise ClipboardRefused("clipboard_restore_failed")
        return owner

    def discard(self, lease):
        lease.widget.destroy()

    def persist(self, selection, owner):
        # Clipboard managers use a separate client. Never wait for them
        # while holding the server grab, or when the selection has changed.
        if selection == self.Gdk.SELECTION_CLIPBOARD and self.owner(selection) == owner:
            self.clips[selection].store()
