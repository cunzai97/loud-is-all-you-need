"""Module entry point: ``python -m loud_dictation``."""

import sys
from pathlib import Path

_PKG_DIR = str(Path(__file__).resolve().parent)
if _PKG_DIR not in sys.path:
    sys.path.insert(0, _PKG_DIR)

from dictation import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
