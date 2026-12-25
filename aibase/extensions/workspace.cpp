#include "detail.hpp"
#include <sstream>

namespace ai_base {
namespace {
using namespace extension_detail;
constexpr size_t file_limit = 8 * 1024 * 1024;
bool hidden(const fs::path& p) {
    for (const auto& part : p) if (part.string().size() > 1 && part.string().front() == '.') return true;
    return false;
}
// Best-effort pathname scan, not a sandbox or a race-free directory snapshot.
// Do not follow observed links; ALL content reads below use pinned directory fds.
std::vector<fs::path> files(const ToolContext& c, const fs::path& start, size_t limit) {
    std::vector<fs::path> result;
    if (fs::is_regular_file(fs::symlink_status(start))) return {start};
    for (fs::recursive_directory_iterator it(start), end; it != end && result.size() < limit; ++it) {
        check_cancel(c);
        if (fs::is_symlink(it->symlink_status()) || hidden(it->path().lexically_relative(fs::absolute(c.cwd)))) {
            it.disable_recursion_pending(); continue;
        }
        if (it->is_regular_file()) result.push_back(workspace_path(c.cwd, it->path().string()));
    }
    std::sort(result.begin(), result.end());
    return result;
}
}
void register_workspace_tools(ToolRegistry& registry, bool allow_edits) {
    using namespace extension_detail;
    std::vector<Tool> tools;
    tools.push_back(guarded_tool("read", "Read workspace text with 1-indexed lines; use offset to continue.",
        object_schema({{"path", str()}, {"offset", integer(1, 2000000000)}, {"limit", integer(1, 2000)}}, {"path"}), false,
        [](const json& a, const ToolContext& c) -> ToolResult {
            std::istringstream input(read_workspace_text(c.cwd, a.at("path").get<std::string>(), file_limit));
            Output out{c}; std::string line; int number = 0, emitted = 0;
            int offset = a.value("offset", 1), limit = a.value("limit", 200);
            while (std::getline(input, line)) {
                check_cancel(c); ++number;
                if (number < offset) continue;
                if (emitted++ >= limit) { out.append("[continue with offset " + std::to_string(number) + "]\n"); break; }
                if (!out.append(std::to_string(number) + ": " + line + '\n')) break;
            }
            if (out.text.empty()) out.append("(no lines)");
            return out.result();
        }, {"read_file"}, false));
    tools.push_back(guarded_tool("list", "List workspace entries without following symlinks.",
        object_schema({{"path", str()}, {"max_depth", integer(0, 12)}, {"limit", integer(1, 2000)}, {"include_hidden", {{"type", "boolean"}}}}), false,
        [](const json& a, const ToolContext& c) -> ToolResult {
            auto start = workspace_path(c.cwd, a.value("path", "."));
            Output out{c}; int count = 0, limit = a.value("limit", 500), depth = a.value("max_depth", 2);
            if (fs::is_regular_file(fs::symlink_status(start))) out.append(start.lexically_relative(fs::absolute(c.cwd)).string() + '\n');
            else for (fs::recursive_directory_iterator it(start), end; it != end; ++it) {
                check_cancel(c);
                auto relative = it->path().lexically_relative(fs::absolute(c.cwd));
                bool symlink = fs::is_symlink(it->symlink_status());
                if (symlink || it.depth() >= depth) it.disable_recursion_pending();
                if (!a.value("include_hidden", false) && hidden(relative)) { it.disable_recursion_pending(); continue; }
                if (count++ >= limit) { out.append("[entry limit reached]\n"); break; }
                if (!out.append(relative.string() + (symlink ? " -> symlink\n" : it->is_directory() ? "/\n" : "\n"))) break;
            }
            if (out.text.empty()) out.append("(no entries)");
            return out.result();
        }, {"list_files"}, false));
    tools.push_back(guarded_tool("grep", "Search literal workspace text, excluding hidden files and symlinks.",
        object_schema({{"query", {{"type", "string"}, {"minLength", 1}, {"maxLength", 4096}}}, {"path", str()},
            {"case_sensitive", {{"type", "boolean"}}}, {"max_results", integer(1, 1000)},
            {"extensions", {{"type", "array"}, {"maxItems", 64}, {"items", str()}}}}, {"query"}), false,
        [](const json& a, const ToolContext& c) -> ToolResult {
            auto start = workspace_path(c.cwd, a.value("path", "."));
            bool sensitive = a.value("case_sensitive", true);
            std::string needle = a.at("query").get<std::string>();
            if (needle.empty() || needle.size() > 4096) throw std::runtime_error("query must be 1..4096 bytes");
            if (!sensitive) needle = lower(needle);
            std::set<std::string> suffixes;
            if (a.contains("extensions")) for (auto& v : a["extensions"]) {
                std::string s = lower(v.get<std::string>());
                if (!s.empty() && s.front() != '.') s.insert(s.begin(), '.');
                suffixes.insert(s);
            }
            Output out{c}; int matches = 0, limit = a.value("max_results", 200);
            auto paths = files(c, start, 5000);
            for (auto& p : paths) {
                check_cancel(c);
                if (!suffixes.empty() && !suffixes.count(lower(p.extension().string()))) continue;
                if (fs::file_size(p) > file_limit) continue;
                std::istringstream input(read_workspace_text(c.cwd, p.string(), file_limit));
                std::string line; int number = 0;
                while (std::getline(input, line)) {
                    check_cancel(c); ++number;
                    if ((sensitive ? line : lower(line)).find(needle) == std::string::npos) continue;
                    if (!out.append(p.lexically_relative(fs::absolute(c.cwd)).string() + ':' + std::to_string(number) + ": " + line + '\n')) break;
                    if (++matches >= limit) break;
                }
                if (matches >= limit || out.truncated) break;
            }
            if (out.text.empty()) out.append("(no matches)");
            if (matches >= limit || paths.size() == 5000) out.append("\n[scan/result limit reached; narrow path]\n");
            return out.result();
        }, {"search_text"}, false));
    if (allow_edits) {
        tools.push_back(guarded_tool("write", "Create or replace an entire workspace file. Always requires approval.",
            object_schema({{"path", str()}, {"content", {{"type", "string"}, {"maxLength", file_limit}}}}, {"path", "content"}), true,
            [](const json& a, const ToolContext& c) -> ToolResult {
                auto path = a.at("path").get<std::string>();
                auto content = a.at("content").get<std::string>();
                if (content.size() > file_limit) throw ToolError("content exceeds 8 MiB");
                check_cancel(c); write_workspace_text(c.cwd, path, content);
                return {"wrote " + std::to_string(content.size()) + " bytes", false, 0, false, {}, false};
            }, {"write_file"}));
        tools.push_back(guarded_tool("replace", "Exact workspace edit; normally old_text must match exactly once. Always requires approval.",
            object_schema({{"path", str()}, {"old_text", str()}, {"new_text", str()}, {"replace_all", {{"type", "boolean"}}}}, {"path", "old_text", "new_text"}), true,
            [](const json& a, const ToolContext& c) -> ToolResult {
                auto path = a.at("path").get<std::string>();
                auto old = a.at("old_text").get<std::string>(), replacement = a.at("new_text").get<std::string>();
                if (old.empty()) throw ToolError("old_text cannot be empty");
                std::string text = read_workspace_text(c.cwd, path, file_limit);
                size_t count = 0, pos = 0;
                while ((pos = text.find(old, pos)) != std::string::npos) { ++count; pos += old.size(); }
                if (!count || (!a.value("replace_all", false) && count != 1)) throw ToolError("old_text must match exactly once unless replace_all=true");
                if (replacement.size() > old.size() && (replacement.size() - old.size() > (file_limit - text.size()) / count)) throw ToolError("replacement exceeds 8 MiB");
                pos = 0;
                while ((pos = text.find(old, pos)) != std::string::npos) {
                    check_cancel(c); text.replace(pos, old.size(), replacement); pos += replacement.size();
                }
                check_cancel(c); write_workspace_text(c.cwd, path, text);
                return {"replaced " + std::to_string(count) + " occurrence(s)", false, 0, false, {}, false};
            }, {"replace_text"}));
        tools.push_back(guarded_tool("delete", "Delete a workspace path. Non-empty directories require recursive=true. Always requires approval.",
            object_schema({{"path", str()}, {"recursive", {{"type", "boolean"}}}}, {"path"}), true,
            [](const json& a, const ToolContext& c) -> ToolResult {
                check_cancel(c);
                auto n = remove_workspace_path(c.cwd, a.at("path").get<std::string>(), a.value("recursive", false));
                return {"deleted " + std::to_string(n) + " entries", false, 0, false, {}, false};
            }, {"delete_path"}));
    }
    add_batch(registry, std::move(tools));
}
void register_artifact_tool(ToolRegistry& registry, ArtifactStore& store) {
    using namespace extension_detail;
    registry.add(guarded_tool("artifact", "Read a byte page from an explicitly configured artifact store; offset is zero-indexed.",
        object_schema({{"id", {{"type", "string"}, {"minLength", 1}}},
            {"offset", {{"type", "integer"}, {"minimum", 0}, {"maximum", SIZE_MAX}}},
            {"limit", {{"type", "integer"}, {"minimum", 1}, {"maximum", SIZE_MAX}}}}, {"id"}), false,
        [&store](const json& a, const ToolContext& c) -> ToolResult {
            const size_t bound = std::min(c.max_output_bytes, c.max_total_output_bytes);
            const size_t limit = a.value("limit", std::min<size_t>(64 * 1024, bound));
            if (limit > bound) throw std::runtime_error("artifact limit exceeds configured output budget");
            check_cancel(c);
            auto page = store.read(a.at("id").get<std::string>(), a.value("offset", size_t{0}), limit);
            check_cancel(c);
            if (page.size() > limit) throw std::runtime_error("artifact store returned more than the requested page limit");
            Output out{c}; out.append(page); return out.result();
        }, {}, false));
}
void register_shell_tool(ToolRegistry& registry) {
    using namespace extension_detail;
    registry.add(guarded_tool("bash", "Execute /bin/sh -c in cwd with inherited user permissions. NOT a sandbox. Always requires approval.",
        object_schema({{"command", str()}}, {"command"}), true,
        [](const json& a, const ToolContext& c) { return run_process("/bin/sh", a.at("command").get<std::string>(), c, true); }, {"shell"}));
}
void register_ask_tool(ToolRegistry& registry) {
    using namespace extension_detail;
    auto choice = object_schema({{"label", str()}, {"description", str()}}, {"label"});
    auto question = object_schema({{"question", {{"type", "string"}, {"minLength", 1}}},
        {"choices", {{"type", "array"}, {"minItems", 2}, {"maxItems", 5}, {"items", choice}}}, {"multiple", {{"type", "boolean"}}}}, {"question"});
    registry.add(guarded_tool("ask", "Ask the user 1..3 focused questions; no file persistence.",
        object_schema({{"questions", {{"type", "array"}, {"minItems", 1}, {"maxItems", 3}, {"items", question}}}}, {"questions"}), false,
        [](const json& a, const ToolContext& c) -> ToolResult {
            if (!c.callbacks.ask) return {"ask callback is unavailable", true, 1, false, {}, false};
            std::string answer = c.callbacks.ask(a); check_cancel(c);
            if (answer.empty()) return {"no answer supplied", true, 1, false, {}, false};
            Output out{c}; out.append(answer); return out.result();
        }, {}, false));
}
} // namespace ai_base
