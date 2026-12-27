# 模块开发与组合运行

同一仓库中可以独立开发桌宠和听写。日常继续使用 `./dictation.sh` 或现有用户服务。组合运行共用一个 GTK 主循环，只启动一套桌宠窗口和录音流程。独立开发桌宠时无需启动听写服务，可直接运行[桌宠子项目](../modules/desktop_pet/README.md)。

| 边界 | 负责的内容 |
| --- | --- |
| `modules/desktop_pet/loud_pet` | 桌宠包发现、图集、绘制、互动、外观面板和菜单。可独立构建 wheel。 |
| `src/loud_dictation/companion` | 适配听写状态、快捷键说明、唤醒指示和原有素材目录。 |
| `src/loud_dictation/dictation_banner.py` | 显示听写段数、提示和预览，正文留在听写端。 |
| `src/loud_dictation/dictation_companion_ui.py` | 将桌宠面板与唤醒设置组合到同一页，分开保存各自字段。 |
| `src/loud_dictation/dictation.py` | 创建窗口并注入回调，负责录音会话、ASR、润色及投递。 |
| `src/loud_dictation/wake_word.py` | 按当前模式检测唤醒词和结束词，以回调报告命中。 |

源码启动时，适配层使用同一检出目录中的桌宠包。根项目的 wheel 包含这份桌宠代码。开发独立桌宠时只需构建子项目。组合模式在同一进程里运行，接口用于限制模块耦合，不提供进程级安全隔离。

## 回归

从仓库根目录执行 `.venv/bin/python -m pytest -q` 会收集两边的测试。独立桌宠测试包括创建本地图集、运行 GTK 主循环和关闭窗口，同时检查未导入听写或语音引擎。组合测试覆盖状态传递、鼠标事件、设置保存和录音入口。
