"""Portable user directories. No import side effects or old assistant/config migration."""
from pathlib import Path
import os
NAME = "slash-is-all-you-need"
def _xdg(key,default):
    path=Path(os.environ.get(key) or default).expanduser()
    # The XDG base directory specification requires absolute paths.
    return (path if path.is_absolute() else default)/NAME
def config_dir():
    return _xdg("XDG_CONFIG_HOME",Path.home()/".config")
def app_data_dir():
    return _xdg("XDG_DATA_HOME",Path.home()/".local/share")
def state_dir():
    return _xdg("XDG_STATE_HOME",Path.home()/".local/state")
CONFIG=config_dir()
DATA=app_data_dir()
STATE=state_dir()
DEFAULT_MODEL=DATA/"models"/"Qwen3-ASR-1.7B"
DEFAULT_CORPUS=DATA/"corpus"
