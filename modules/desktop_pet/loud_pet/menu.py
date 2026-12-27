"""Pet actions shared by standalone and embedded GTK menus."""
from typing import Callable

from .pack import normalize_companion_prefs
from .window import Gtk, PetWindow


def append_pet_menu(menu: Gtk.Menu, window: PetWindow | None, settings: dict,
                    update: Callable[[dict], None], *, gtk=Gtk) -> None:
    """Send only changed appearance keys to the host that owns the settings."""
    is_pet = window is not None and window.active_mode == "pet"
    if is_pet:
        poke = gtk.MenuItem(label=f"逗一逗{window.active_pet_name or '小鱼'}")
        poke.connect("activate", lambda *_: window.poke())
        menu.append(poke)
        sizes = gtk.MenuItem(label="桌宠大小")
        submenu = gtk.Menu()
        current = normalize_companion_prefs(settings)["size"]
        for px, name in ((144, "小"), (208, "中"), (272, "大"), (336, "超大"), (400, "巨型")):
            option = gtk.CheckMenuItem(label=f"{name}（{px} px）")
            option.set_active(current == px)
            if current != px:
                option.connect("activate", lambda _, value=px: update({"size": value}))
            submenu.append(option)
        sizes.set_submenu(submenu)
        menu.append(sizes)
    switch = gtk.MenuItem(label="切换到经典悬浮球" if is_pet else "切换到桌宠模式")
    switch.connect("activate", lambda *_: update({"style": "orb" if is_pet else "pet"}))
    menu.append(switch)
