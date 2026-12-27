# 独立桌宠

这个目录是一个可以单独复制、测试和打包的 Python 项目。它负责图集、动画、鼠标互动、靠边隐藏、外观面板和桌宠菜单。运行时需要 Python 3.10+、GTK 3、PyGObject、PyCairo、NumPy 和 Pillow。Linux 发行版提供的 GTK 和 Python 绑定需要在所用 Python 环境中可见。

在本目录运行以下命令。将素材目录替换为存放桌宠子目录的位置，每个子目录含 `pet.json` 及图集。默认也查找 `~/.codex/pets`。没有可用图集时会显示悬浮球。

```bash
python -m loud_pet --pack-dir "$HOME/.config/slash-is-all-you-need/pets" --pet-id dafeiyu --size 272
python -m pytest -q
python -m pip wheel --no-deps . -w dist
```

安装后可用 `loud-pet` 启动。左键轻点跳跃，连续点击挥手送爱心，拖动移动，右键可改大小、切换外观或退出。独立运行时只在当前进程保存调整，不读写听写配置，也不申请麦克风。GTK 测试需要可用显示器，可使用 `xvfb-run -a python -m pytest -q`。

## 嵌入 GTK 3 应用

在 GTK 主线程创建一个 `PetWindow`。宿主提供需要的回调，决定如何保存位置、构建菜单和处理关闭。所有回调均可省略。

```python
from pathlib import Path
from loud_pet.window import Gtk, PetHooks, PetWindow

window = PetWindow(PetHooks(on_close=Gtk.main_quit), pack_dirs=(Path("./pets"),))
window.apply_companion_settings({"style": "pet", "size": 208})
window.set_activity("idle", "已就绪")
window.set_indicator(True, "服务在线")
window.show_all()
Gtk.main()
```

- `set_activity(state, text)` 接收显示状态和提示。支持 `idle`、`warming`、`listening`、`processing`、`polishing`、`success`、`saved` 和 `error`。非空闲状态优先于点击动画。
- `PetHooks` 只含右键菜单、位置变化、关闭窗口和读取音量标量的回调。后台任务应通过 `GLib.idle_add` 在 GTK 主线程更新窗口。
- `loud_pet.appearance.AppearancePanel.values()` 返回外观选项。`loud_pet.menu.append_pet_menu` 通过回调提交修改的字段。持久化由宿主负责。
