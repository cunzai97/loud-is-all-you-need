#include "ai_base/adapters.hpp"
#include <limits>

namespace ai_base {
namespace {
// Deliberately bounded file-backed artifacts: 8 MiB per artifact and 64 KiB per
// read page. The fd-relative reader also enforces the bound if a file grows.
constexpr size_t artifact_limit = 8 * 1024 * 1024;
constexpr size_t page_limit = 64 * 1024;
std::string artifact_name(const std::string& id) {
    if (!valid_name(id)) throw std::runtime_error("invalid artifact id");
    return id + ".artifact";
}
} // namespace

FileArtifactStore::FileArtifactStore(fs::path root)
    // Reuse the files adapter's private, no-symlink directory initializer. This
    // creates no sessions and never reads config, environment, or credentials.
    : root_(FileSessionStore(std::move(root)).root()) {}

std::string FileArtifactStore::save(const std::string& content) {
    if (content.size() > artifact_limit) throw std::runtime_error("artifact exceeds 8 MiB limit");
    const std::string id = "artifact-" + make_id();
    // The writer pins root/parents and uses a 0600 same-directory temporary,
    // fsync and renameat. There is no permissive pathname fallback on failure.
    write_workspace_text(root_, artifact_name(id), content);
    return id;
}

std::string FileArtifactStore::read(const std::string& id, size_t offset, size_t limit) {
    const std::string name = artifact_name(id);
    if (limit > page_limit) throw std::runtime_error("artifact read page exceeds 64 KiB limit");
    if (offset > std::numeric_limits<size_t>::max() - limit)
        throw std::runtime_error("artifact read offset overflow");
    // Bounded buffering avoids a second insecure pathname open for pagination.
    const std::string content = read_workspace_text(root_, name, artifact_limit);
    if (offset >= content.size()) return {};
    return content.substr(offset, limit);
}
} // namespace ai_base
