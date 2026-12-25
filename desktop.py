from __future__ import annotations

import socket
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import uvicorn
from PySide6.QtCore import QUrl
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QMainWindow


def serve() -> None:
    uvicorn.run("app.main:app", host="127.0.0.1", port=8765, log_level="warning")


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def start_asr_worker() -> subprocess.Popen | None:
    if port_open(8766):
        return None
    root = Path(sys.executable).resolve().parent
    executable = root / ("LocalVoiceASR.exe" if sys.platform == "win32" else "LocalVoiceASR")
    if executable.is_file():
        return subprocess.Popen([str(executable)], cwd=root)
    return None


def wait_for_port() -> None:
    for _ in range(120):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", 8765)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError("后端启动超时")


class Window(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Local Voice AI")
        self.resize(1440, 960)
        web = QWebEngineView(self)
        web.page().featurePermissionRequested.connect(
            lambda origin, feature: web.page().setFeaturePermission(
                origin, feature, QWebEnginePage.PermissionPolicy.PermissionGrantedByUser
            )
        )
        web.setUrl(QUrl("http://127.0.0.1:8765"))
        self.setCentralWidget(web)


if __name__ == "__main__":
    os.environ.setdefault("ASR_SERVICE_URL", "http://127.0.0.1:8766")
    asr_process = start_asr_worker()
    threading.Thread(target=serve, daemon=True).start()
    wait_for_port()
    application = QApplication(sys.argv)
    window = Window()
    window.show()
    code = application.exec()
    if asr_process is not None:
        asr_process.terminate()
    raise SystemExit(code)
