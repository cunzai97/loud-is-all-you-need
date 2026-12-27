"""Exercise the standalone GTK main loop with a synthetic local pack."""
import json
import subprocess
from pathlib import Path
import sys

import pytest
from PIL import Image

from loud_pet.window import Gtk


def test_standalone_has_no_host_dependency(tmp_path):
    if not Gtk.init_check()[0]:
        pytest.skip("requires GTK display")
    pack = tmp_path / "mock-pet"
    pack.mkdir()
    (pack / "pet.json").write_text(json.dumps({"name": "mini", "file": "sheet.png"}))
    Image.new("RGBA", (80, 90), (20, 180, 240, 255)).save(pack / "sheet.png")
    # Start without the host source tree. Check that main() maps a real window
    # and dispatches the close callback, so the GTK loop can terminate cleanly.
    code = """
import sys
from loud_pet.__main__ import main
from loud_pet.window import GLib, Gtk, PetWindow
seen = []
def close():
    for window in Gtk.Window.list_toplevels():
        if isinstance(window, PetWindow) and window.get_visible():
            seen.append(window.active_pet_name)
            window.destroy()
            return False
    return True
GLib.timeout_add(50, close)
assert main(["--pack-dir", sys.argv[1], "--pet-id", "mock-pet"]) == 0
assert seen == ["mini"]
assert not any(m.startswith(("dictation", "wake_word", "slash_paths", "sherpa_onnx",
                             "torch", "webrtcvad")) for m in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True,
                   cwd=Path(__file__).resolve().parents[1], timeout=10)
