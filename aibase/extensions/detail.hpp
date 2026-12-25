#pragma once
#include "ai_base/extensions.hpp"
#include <algorithm>
#include <set>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ai_base::extension_detail {
constexpr size_t output_limit = 64 * 1024;
inline void check_cancel(const ToolContext& c) { c.check(); }
// Add a diagnostic without ever subtracting a larger size from an unsigned budget.
inline bool append_diagnostic(std::string& text, const std::string& notice, size_t limit) {
    const size_t take = std::min(notice.size(), limit);
    const size_t keep = std::min(text.size(), limit - take);
    const bool lost = keep != text.size() || take != notice.size();
    text.resize(keep);
    text.append(notice, 0, take);
    return lost;
}
inline json object_schema(json properties, json required = json::array()) {
    return {{"type", "object"}, {"properties", std::move(properties)},
            {"required", std::move(required)}, {"additionalProperties", false}};
}
inline json str() { return {{"type", "string"}}; }
inline json integer(int minimum, int maximum) {
    return {{"type", "integer"}, {"minimum", minimum}, {"maximum", maximum}};
}
inline std::string lower(std::string s) {
    for (char& ch : s) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
    return s;
}
// Retain bounded full output for Runtime's optional artifact store. Streaming
// is independently inline-bounded; reaching that bound does not stop collection.
struct Output {
    const ToolContext& context;
    std::string text;
    size_t streamed = 0;
    bool truncated = false;
    explicit Output(const ToolContext& c) : context(c) {}
    void stream(const std::string& s) {
        check_cancel(context);
        const size_t limit = std::min(context.max_output_bytes, context.max_total_output_bytes);
        const size_t room = limit - std::min(streamed, limit);
        const size_t n = std::min(s.size(), room);
        if (n && context.output) { streamed += n; context.output(s.substr(0, n)); }
        check_cancel(context);
    }
    bool append(const std::string& s) {
        check_cancel(context);
        const size_t room = context.max_total_output_bytes - std::min(text.size(), context.max_total_output_bytes);
        const size_t n = std::min(s.size(), room);
        std::string chunk = s.substr(0, n);
        text += chunk;
        stream(chunk);
        if (n != s.size()) truncated = true;
        return !truncated;
    }
    std::string finish() {
        if (truncated) {
            const std::string notice = "\n[output truncated; narrow the request]\n";
            append_diagnostic(text, notice, context.max_total_output_bytes);
            stream(notice);
        }
        return text;
    }
    ToolResult result() { auto content = finish(); return {std::move(content), false, 0, truncated, {}, false}; }
};
inline Tool guarded_tool(std::string name, std::string description, json schema, bool approval,
        std::function<ToolResult(const json&, const ToolContext&)> handler,
        std::vector<std::string> aliases = {}, bool side_effects = true) {
    Tool t;
    t.name = std::move(name); t.description = std::move(description);
    t.parameters = schema; t.requires_approval = approval; t.aliases = std::move(aliases);
    t.side_effects = side_effects;
    t.execute = [schema, handler, side_effects](const json& a, const ToolContext& c) -> ToolResult {
        bool entered = false;
        auto error_result = [&](std::string error) -> ToolResult {
            const bool truncated = error.size() > c.max_total_output_bytes;
            error.resize(std::min(error.size(), c.max_total_output_bytes));
            return {std::move(error), true, 1, truncated, {}, entered && side_effects};
        };
        try {
            validate_arguments(schema, a); check_cancel(c);
            ToolContext execution_context = c; execution_context.side_effects = side_effects;
            entered = true;
            auto result = handler(a, execution_context);
            // Preserve a supervised process's already classified cancellation or
            // timeout result (including captured output and uncertainty).
            // Runtime checks cancellation/deadline after return without losing
            // this already-known result; never throw it away in a post-check.
            if (result.content.size() > c.max_total_output_bytes) {
                append_diagnostic(result.content, "\n[output truncated; narrow the request]\n", c.max_total_output_bytes);
                result.truncated = true;
            }
            return result;
        }
        catch (const ToolError& e) {
            auto result = error_result(std::string("Error: ") + e.what());
            result.exit_code = e.exit_code; result.execution_uncertain = e.execution_uncertain;
            return result;
        }
        catch (const std::exception& e) { return error_result(std::string("Error: ") + e.what()); }
        catch (...) { return error_result("Error: tool callback failed"); }
    };
    return t;
}
inline void add_batch(ToolRegistry& registry, std::vector<Tool> tools) {
    // Registry copy gives all-or-nothing registration including alias collisions.
    ToolRegistry staged = registry;
    for (auto& t : tools) staged.add(std::move(t));
    registry = std::move(staged);
}
// This is package-relative validation, not a replacement for workspace_path.
// Reject all symlinks in a package path (stricter than accepting contained links).
inline fs::path package_path(const fs::path& root, const std::string& relative) {
    fs::path p(relative);
    if (relative.find('\0') != std::string::npos || p.empty() || p.is_absolute() || p.has_root_path()) throw std::runtime_error("package path must be relative");
    fs::path result = root;
    for (const auto& part : p) {
        if (part == "..") throw std::runtime_error("package traversal is forbidden");
        if (part == ".") continue;
        result /= part;
        if (fs::is_symlink(fs::symlink_status(result))) throw std::runtime_error("package symbolic links are forbidden: " + result.string());
    }
    return result;
}
inline fs::path package_root(const fs::path& p) {
    fs::path absolute = fs::absolute(p).lexically_normal();
    fs::path current = absolute.root_path();
    for (const auto& part : absolute.relative_path()) {
        current /= part;
        if (fs::is_symlink(fs::symlink_status(current))) throw std::runtime_error("package root contains a symbolic link");
    }
    if (!fs::is_directory(absolute)) throw std::runtime_error("extension directory does not exist: " + absolute.string());
    return absolute;
}
// Pin every directory component with openat + O_NOFOLLOW. A later pathname
// replacement cannot redirect the returned file descriptor outside the package.
struct PackageFile {
    int fd = -1;
    explicit PackageFile(int value) : fd(value) {}
    PackageFile(const PackageFile&) = delete;
    PackageFile& operator=(const PackageFile&) = delete;
    ~PackageFile() { if (fd >= 0) ::close(fd); }
    fs::path pinned_path() const { return fs::path("/proc/self/fd") / std::to_string(fd); }
};
inline PackageFile open_package_file(const fs::path& root, const std::string& relative, bool executable = false) {
    auto path = package_path(root, relative);
    auto absolute = fs::absolute(path).lexically_normal();
    PackageFile directory(::open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (directory.fd < 0) throw std::runtime_error("cannot open package filesystem root");
    std::vector<fs::path> parts;
    for (auto& part : absolute.relative_path()) parts.push_back(part);
    if (parts.empty()) throw std::runtime_error("package resource must be a file");
    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        int next = ::openat(directory.fd, parts[i].c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (next < 0) throw std::runtime_error("cannot safely open package directory: " + absolute.string());
        ::close(directory.fd); directory.fd = next;
    }
    PackageFile file(::openat(directory.fd, parts.back().c_str(),
        (executable ? O_PATH : O_RDONLY | O_NONBLOCK) | O_NOFOLLOW | O_CLOEXEC));
    if (file.fd < 0) throw std::runtime_error("cannot safely open package file: " + absolute.string());
    struct stat status{};
    if (::fstat(file.fd, &status) < 0 || !S_ISREG(status.st_mode)) throw std::runtime_error("package resource must be a regular file");
    // Explicit prvalue construction makes ownership transfer safe in C++17.
    int fd = file.fd; file.fd = -1;
    return PackageFile(fd);
}
} // namespace ai_base::extension_detail
