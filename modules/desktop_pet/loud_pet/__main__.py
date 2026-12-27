"""Run the pet on its own, without loading any host application."""
import argparse
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="独立桌宠（GTK 3）")
    parser.add_argument("--pack-dir", type=Path, action="append", default=[],
                        help="包含多个桌宠子目录的素材目录，可以重复指定")
    parser.add_argument("--pet-id", help="桌宠目录名")
    parser.add_argument("--size", type=int, default=208, help="桌宠宽度（96–480 像素）")
    args = parser.parse_args(argv)
    from .menu import append_pet_menu
    from .window import Gtk, PetHooks, PetWindow

    if not Gtk.init_check()[0]:
        parser.error("请在可用的 GTK 桌面环境中启动")
    settings = {"size": args.size, "pet_id": args.pet_id}

    def update(changes):
        settings.update(changes)
        window.apply_companion_settings(settings)

    def show_menu(event):
        menu = Gtk.Menu()
        append_pet_menu(menu, window, settings, update)
        close = Gtk.MenuItem(label="退出桌宠")
        close.connect("activate", lambda *_: window.destroy())
        menu.append(close)
        menu.show_all()
        menu.popup_at_pointer(event)

    window = PetWindow(PetHooks(on_menu=show_menu, on_close=Gtk.main_quit),
                       pack_dirs=tuple(args.pack_dir))
    update({})
    window.show_all()
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
