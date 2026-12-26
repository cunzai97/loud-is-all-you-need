"""Synthetic application fixture. No running desktop, audio or worker."""
from unittest.mock import Mock
import threading
import dictation as d
from types import SimpleNamespace
def app():
    a = d.DictationApplication.__new__(d.DictationApplication)
    a.session = d.Session(11)
    a.closed = False
    a.banner = Mock()
    a.x11 = Mock()
    a.x11.active_window.return_value = 11
    a._clip_restore = {}
    a.last_text = a.pending_text = ""
    a.session_active = False
    a._stop_lock = threading.RLock()
    a._asr_warming = False
    a._asr_unloading = False
    a._settings_open = False
    a._pending_stop_active = False
    a._preview_inflight = False
    a.delivered_count = 0
    a.error_count = 0
    a._failed_audio = []
    a._recent_sessions = d.deque(maxlen=3)
    a._recovered_text = ""
    a._recovery_inflight = False
    a._recovery_cancel = threading.Event()
    a.bubble = Mock()
    return a
