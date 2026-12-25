# IC 工具装配示例

IC 逻辑仅位于此示例，不进入通用核心或 extensions。`ic_tools.hpp/.cpp` 从只读的 `ic-design-agent-offline/src/agent/agent-runtime.cpp` 抽取三个现有确定性工具及其必要文本扫描算法，schema 与 handler 在同一实现里。没有 agent_config、Provider、session、Web 或全局 IC 注册依赖。

```cpp
#include "ai_base/extensions.hpp"
#include "ic_tools.hpp"

ai_base::ToolRegistry tools;
ai_base::register_workspace_tools(tools); // 可选，只读
ai_base::register_ic_tools(tools);        // 显式增加三个 IC 工具
// 如需技能，显式注册，然后由应用追加这个 prompt 片段：
auto skill_prompt = ai_base::register_skill_tools(tools, "examples/ic-agent/skills");
```

构建后可直接运行：

```sh
AI_BASE_URL=http://127.0.0.1:8080/v1 AI_BASE_MODEL=local \
  ./bin/ic-agent '盘点工程' /path/to/project
# 第三个位置参数可显式指定 Skills 目录
./bin/ic-agent '检查 RTL' /path/to/project ./examples/ic-agent/skills
```

三个工具：

- `ic_project_summary`：RTL、约束/功耗意图、流程脚本、报告、实现数据、网表、波形分类计数及样例；提取常见 design unit，最多 50000 文件；`file_limit_reached` 提醒到达扫描预算。它不是完整项目编译/依赖图。
- `hdl_outline`：Verilog/SystemVerilog/VHDL 的词法声明、function/task、include/import 与行号；不是 HDL parser/elaborator，不保证识别多行或宏展开后的语法。
- `report_metrics`：从 EDA 报告抽取 WNS/TNS/slack/PPA/DRC/LVS/状态关键词证据，可自定义关键词。报告里包含 `error`/`failed` 本身不会使工具执行失败，只有实际 handler 异常才 `is_error=true`；不推断 signoff 成功。

三个 handler 都只读 `ToolContext.cwd` 内的文件、复用 files adapter 的 fd-based `read_workspace_text`（拒绝符号链接），`workspace_path` 仅用于扫描/显示，用冻结 API 的 `ToolContext.output` 做实时输出（这个 API 的字段名不是旧代码的 `on_output`）。有取消检查、8 MiB 文件读取上限、64 KiB 累计输出预算；过大/无法打开/越界明确返回 ToolResult 错误。inventory 可统计超大 HDL，但跳过其声明提取；声明名称最多保留 512 字节，避免病态输入使中间 JSON 占用失控。扫描不会跟随发现的符号链接；隐藏文件与目录不统计。

`skills/` 是从旧项目 `agent-data/skills/` 原样复制的三个 IC 专用技能：`ic-rtl-review`、`ic-sta-analysis`、`ic-flow-debug`。没有通用默认 system prompt、默认工具集或自动技能加载。

将 `ic_tools.cpp` 与通用 core/文件 adapter 链接即可单独使用 IC 工具；不必链接通用扩展。启用技能时另链接 `extensions/packages.cpp`（其中外部进程注册符号需要 `extensions/process.cpp`），或链接全部通用扩展。
