"""Keep the application's existing pet directory ahead of shared packs."""
from loud_pet import pack
from loud_pet.pack import (
    DEFAULT_COMPANION_PREFS, PetPack, _parse_manifest, look_direction_frame,
    normalize_companion_prefs, rgba_to_premultiplied_bgra,
)
from slash_paths import config_dir


def pets_dirs(extra_dirs=()):
    return pack.pets_dirs((config_dir() / "pets", *extra_dirs))


def discover_pet_packs(extra_dirs=()):
    return pack.discover_pet_packs(tuple(pets_dirs(extra_dirs)))


def load_pet_pack(pet_id, extra_dirs=(), *, verify_sha256=True):
    return pack.load_pet_pack(pet_id, tuple(pets_dirs(extra_dirs)), verify_sha256=verify_sha256)
