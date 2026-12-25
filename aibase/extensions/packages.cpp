#include "detail.hpp"
#include <cmath>
#include <cerrno>
#include <sstream>
#include <unistd.h>

namespace ai_base {
namespace {
using namespace extension_detail;
void require(bool condition, const std::string& error) { if (!condition) throw std::runtime_error(error); }
void schema_check(const json& s, unsigned depth = 0) {
    require(depth < 32 && s.is_object(), "invalid or overly deep parameter schema");
    static const std::set<std::string> keys = {"type", "description", "title", "default", "properties", "required", "additionalProperties", "items", "enum", "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"};
    for (auto it = s.begin(); it != s.end(); ++it) require(keys.count(it.key()), "unsupported schema keyword: " + it.key());
    require(s.contains("type") && s["type"].is_string(), "schema needs a string type");
    std::string type = s["type"].get<std::string>();
    require(type == "object" || type == "array" || type == "string" || type == "integer" || type == "number" || type == "boolean" || type == "null", "unsupported schema type");
    for (auto key : {"description", "title"}) if (s.contains(key)) require(s[key].is_string(), "schema annotation must be string");
    if (s.contains("enum")) require(s["enum"].is_array() && !s["enum"].empty(), "schema enum must be nonempty array");
    for (auto key : {"minimum", "maximum"}) if (s.contains(key)) {
        require(type == "number" || type == "integer", "numeric bounds on nonnumeric schema");
        require(s[key].is_number() && std::isfinite(s[key].get<double>()), "schema numeric bounds must be finite numbers");
    }
    for (auto key : {"minLength", "maxLength", "minItems", "maxItems"}) if (s.contains(key)) {
        require((std::string(key).find("Length") != std::string::npos ? type == "string" : type == "array"), "schema size bounds on wrong type");
        require(s[key].is_number_integer() && s[key].get<int64_t>() >= 0, "schema size bounds must be nonnegative integers");
    }
    for (auto pair : {std::pair{"minimum", "maximum"}, std::pair{"minLength", "maxLength"}, std::pair{"minItems", "maxItems"}})
        if (s.contains(pair.first) && s.contains(pair.second)) require(s[pair.first].get<double>() <= s[pair.second].get<double>(), "inverted schema bounds");
    if (type == "object") {
        require(s.contains("properties") && s["properties"].is_object(), "object schema needs properties");
        require(s.contains("additionalProperties") && s["additionalProperties"].is_boolean() && !s["additionalProperties"].get<bool>(), "object schema must declare additionalProperties=false");
        for (auto& property : s["properties"]) schema_check(property, depth + 1);
        if (s.contains("required")) {
            require(s["required"].is_array(), "schema required must be array");
            std::set<std::string> names;
            for (auto& name : s["required"]) {
                require(name.is_string(), "schema required item must be string");
                auto n = name.get<std::string>();
                require(s["properties"].contains(n) && names.insert(n).second, "invalid or duplicate required property");
            }
        }
    } else require(!s.contains("properties") && !s.contains("required") && !s.contains("additionalProperties"), "object keywords on nonobject schema");
    if (type == "array") {
        require(s.contains("items"), "array schema needs items"); schema_check(s["items"], depth + 1);
    } else require(!s.contains("items"), "items on nonarray schema");
    if (s.contains("default")) validate_arguments(s, s["default"]);
    if (s.contains("enum")) {
        json plain = s; plain.erase("enum"); plain.erase("default");
        for (auto& value : s["enum"]) validate_arguments(plain, value);
    }
}
std::vector<fs::path> package_dirs(const fs::path& root) {
    std::vector<fs::path> result;
    for (auto& entry : fs::directory_iterator(root)) {
        require(!fs::is_symlink(entry.symlink_status()), "symbolic link in extension directory: " + entry.path().string());
        if (!entry.is_directory()) continue;
        require(valid_name(entry.path().filename().string()), "invalid package directory name");
        // Explicit disable is supported; malformed enabled packages are never silently hidden.
        auto disabled = package_path(root, entry.path().filename().string() + "/.disabled");
        if (fs::exists(disabled)) { require(fs::is_regular_file(disabled), ".disabled must be a regular file"); continue; }
        result.push_back(entry.path());
    }
    std::sort(result.begin(), result.end()); return result;
}
std::string frontmatter(const std::string& text, const std::string& key) {
    std::istringstream input(text); std::string line;
    if (!std::getline(input, line) || line != "---") return "";
    while (std::getline(input, line) && line != "---") {
        if (line.compare(0, key.size() + 1, key + ':') != 0) continue;
        auto value = line.substr(key.size() + 1);
        auto begin = value.find_first_not_of(" \t\r");
        if (begin == std::string::npos) return "";
        value = value.substr(begin); value.erase(value.find_last_not_of(" \t\r") + 1);
        if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') || (value.front() == '\'' && value.back() == '\''))) value = value.substr(1, value.size() - 2);
        return value;
    }
    return "";
}
}
void register_process_tools(ToolRegistry& registry, const fs::path& directory) {
    using namespace extension_detail;
    const auto root = package_root(directory);
    std::vector<Tool> tools;
    for (const auto& dir : package_dirs(root)) {
        try {
            auto manifest_path = package_path(dir, "tool.json");
            require(fs::is_regular_file(manifest_path), "tool.json is missing or not a regular file");
            auto manifest_file = open_package_file(dir, "tool.json");
            json m = json::parse(read_text(manifest_file.pinned_path(), 1024 * 1024));
            require(m.is_object(), "manifest must be object");
            const std::set<std::string> fields = {"name", "description", "command", "approval", "parameters", "side_effects"};
            for (auto it = m.begin(); it != m.end(); ++it) require(fields.count(it.key()), "unknown manifest field: " + it.key());
            for (auto key : {"name", "description", "command", "approval"}) require(m.contains(key) && m[key].is_string() && !m[key].get<std::string>().empty(), std::string("manifest needs string ") + key);
            if (m.contains("side_effects")) require(m["side_effects"].is_boolean(), "side_effects must be boolean");
            auto name = m["name"].get<std::string>(), command = m["command"].get<std::string>(), approval = m["approval"].get<std::string>();
            require(valid_name(name), "invalid tool name");
            require(command.find('/') == std::string::npos && command.find('\\') == std::string::npos && command.find("..") == std::string::npos && command != "." && command.find('\0') == std::string::npos, "command must be a plain package-root filename");
            require(approval == "always" || approval == "never", "approval must be always or never");
            require(m.contains("parameters"), "manifest needs parameters"); schema_check(m["parameters"]);
            require(m["parameters"]["type"] == "object", "tool parameters must be object schema");
            auto exe = package_path(dir, command);
            require(fs::is_regular_file(exe) && ::access(exe.c_str(), X_OK) == 0, "command is not an executable regular file");
            tools.push_back(guarded_tool(name, m["description"].get<std::string>(), m["parameters"], approval == "always",
                [dir, command](const json& a, const ToolContext& c) {
                    // Check again at invocation; never cache a symlink target.
                    auto executable = package_path(dir, command);
                    require(package_root(dir) == dir && fs::is_regular_file(executable) && ::access(executable.c_str(), X_OK) == 0, "tool executable changed or unavailable");
                    auto pinned = open_package_file(dir, command, true);
                    return run_process(pinned.pinned_path(), a.dump(), c);
                }, {}, m.value("side_effects", true)));
        } catch (const std::exception& e) { throw std::runtime_error(dir.string() + ": " + e.what()); }
    }
    // Passing an explicit directory is a trust decision by the assembling application.
    // approval=never is NOT sandboxed and must only be used for audited trusted code.
    add_batch(registry, std::move(tools));
}
std::string register_skill_tools(ToolRegistry& registry, const fs::path& directory) {
    using namespace extension_detail;
    const auto root = package_root(directory);
    std::map<std::string, fs::path> skills;
    std::string prompt = "Available skills (load instructions explicitly with skill):\n";
    for (const auto& dir : package_dirs(root)) {
        auto file = package_path(dir, "SKILL.md");
        require(fs::is_regular_file(file), "skill directory needs regular SKILL.md: " + dir.string());
        auto pinned = open_package_file(dir, "SKILL.md");
        auto text = read_text(pinned.pinned_path(), output_limit);
        auto description = frontmatter(text, "description");
        require(!description.empty() && description.size() <= 4096, "skill needs a nonempty description (<=4096 bytes): " + dir.string());
        auto id = dir.filename().string(); skills.emplace(id, dir);
        auto entry = "- " + id + ": " + description + '\n';
        require(prompt.size() + entry.size() <= output_limit, "skill index exceeds 64 KiB"); prompt += entry;
    }
    auto load = [skills](const json& a, const ToolContext& c, bool resource) -> ToolResult {
        auto id = a.at("name").get<std::string>();
        auto it = skills.find(id);
        require(it != skills.end(), "unknown or disabled skill: " + id);
        auto root = package_root(it->second);
        auto path = package_path(root, resource ? a.at("path").get<std::string>() : "SKILL.md");
        require(fs::is_regular_file(path), "skill resource is not a regular file");
        auto pinned = open_package_file(root, resource ? a.at("path").get<std::string>() : "SKILL.md");
        Output out{c};
        // Read incrementally so large resources retain a bounded prefix with
        // honest truncation metadata, rather than failing at the inline limit.
        for (;;) {
            check_cancel(c);
            char buffer[8192];
            ssize_t n = ::read(pinned.fd, buffer, sizeof(buffer));
            if (n < 0 && errno == EINTR) continue;
            require(n >= 0, "cannot read skill resource");
            if (!n) break;
            if (!out.append(std::string(buffer, static_cast<size_t>(n)))) break;
        }
        return out.result();
    };
    std::vector<Tool> tools;
    tools.push_back(guarded_tool("skill", "Load the instructions of an indexed skill; scripts are never automatically executed.",
        object_schema({{"name", str()}}, {"name"}), false,
        [load](const json& a, const ToolContext& c) { return load(a, c, false); }, {"load_skill"}, false));
    tools.push_back(guarded_tool("skill_resource", "Read a text resource relative to an indexed skill directory. Absolute paths, traversal and symbolic links are forbidden.",
        object_schema({{"name", str()}, {"path", str()}}, {"name", "path"}), false,
        [load](const json& a, const ToolContext& c) { return load(a, c, true); }, {}, false));
    add_batch(registry, std::move(tools));
    return skills.empty() ? "" : prompt;
}
} // namespace ai_base
