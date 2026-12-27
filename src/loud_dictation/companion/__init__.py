"""Composition boundary between the source checkout and the desktop pet package."""
from pathlib import Path
import sys

# Direct script launches use the matching checkout, even if an older wheel exists.
_project = Path(__file__).resolve().parents[3] / "modules" / "desktop_pet"
if _project.is_dir() and str(_project) not in sys.path:
    sys.path.insert(0, str(_project))

from loud_pet.appearance import AppearancePanel
from loud_pet.menu import append_pet_menu
from .bubble import Bubble, PetHooks

__all__ = ["AppearancePanel", "Bubble", "PetHooks", "append_pet_menu"]
