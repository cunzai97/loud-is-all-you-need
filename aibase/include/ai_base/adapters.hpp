#pragma once
#include "runtime.hpp"
namespace ai_base {
struct OpenAIConfig {
    std::string base_url = "http://127.0.0.1:8080/v1";
    std::string model = "local";
    std::string api_key;
    int timeout_seconds = 600;
    bool stream = true;
    bool include_usage = true;
    json extra_body = json::object();
    // Empty: embedded Mozilla public roots. Explicit PEM file: REPLACES those
    // roots (e.g. a private company CA); verification is never disabled.
    fs::path ca_file;
};
class OpenAIModel : public Model {
public:
    explicit OpenAIModel(OpenAIConfig config) : config_(std::move(config)) {}
    ModelResponse complete(const ModelRequest&, const Callbacks& = {}) override;
private:
    OpenAIConfig config_;
};
class FileSessionStore : public SessionStore {
public:
    explicit FileSessionStore(fs::path root);
    json load(const std::string&) override;
    void save(const json&) override;
    std::unique_ptr<SessionLease> acquire(const std::string&) override;
    fs::path root() const { return root_; }
private:
    fs::path root_;
};
class FileArtifactStore : public ArtifactStore {
public:
    explicit FileArtifactStore(fs::path root);
    std::string save(const std::string&) override;
    std::string read(const std::string&, size_t offset = 0, size_t limit = 64 * 1024) override;
private:
    fs::path root_;
};
std::string read_text(const fs::path&, size_t limit = 2 * 1024 * 1024);
void write_private_atomic(const fs::path&, const std::string&);
// Display/scan path only, NOT an authorization to subsequently open a pathname.
// Existing symlink components are rejected, but filesystem scans can still race.
fs::path workspace_path(const fs::path& root, const std::string& input);
// POSIX fd-relative workspace I/O: pin root and each parent, never follow symlinks.
// Reject NUL, all '..' components, and the root itself; absolute input must be
// lexically inside root. Root and its ancestors must also be real directories.
// Read/write reject links (even in-workspace links); delete unlinks links, never
// their targets. Missing write parents are created. These are NOT an OS sandbox:
// concurrent directory renames, hard links, mounts and same-user mutation are
// not isolated. Replace callers get confinement, not a transactional read/edit.
std::string read_workspace_text(const fs::path& root, const std::string& input,
                                size_t limit = 2 * 1024 * 1024);
void write_workspace_text(const fs::path& root, const std::string& input, const std::string& text);
uintmax_t remove_workspace_path(const fs::path& root, const std::string& input, bool recursive = false);
} // namespace ai_base
