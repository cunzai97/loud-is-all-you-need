#pragma once
#include "adapters.hpp"
namespace ai_base {
// Explicit product assembly: nothing here is auto-registered by Runtime.
void register_workspace_tools(ToolRegistry&, bool allow_edits = false);
void register_shell_tool(ToolRegistry&); // always asks approval; not a sandbox
void register_ask_tool(ToolRegistry&);
void register_artifact_tool(ToolRegistry&, ArtifactStore&); // explicit trusted store, paged read-only access
void register_process_tools(ToolRegistry&, const fs::path& directory);
// Returns prompt fragment listing enabled skill descriptions; registers skill
// and skill_resource. No skill scripts are automatically executed.
std::string register_skill_tools(ToolRegistry&, const fs::path& directory);
ToolResult run_process(const fs::path& executable, const std::string& stdin_json,
                       const ToolContext& context, bool shell = false);
} // namespace ai_base
