#include "ai_base/adapters.hpp"
#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>

namespace ai_base {
namespace {
struct Fd {
    int fd;
    explicit Fd(int value) : fd(value) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& other) noexcept : fd(other.fd) { other.fd = -1; }
    Fd& operator=(Fd&& other) noexcept {
        if (fd >= 0) ::close(fd);
        fd = other.fd; other.fd = -1; return *this;
    }
    ~Fd() { if (fd >= 0) ::close(fd); }
};
void fail(const std::string& what) { throw std::runtime_error(what + ": " + std::strerror(errno)); }
void private_dir(const fs::path& root);
}
std::string read_text(const fs::path& path, size_t limit) {
    Fd file{::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    if (file.fd < 0) fail("cannot read " + path.string());
    struct stat st{};
    if (::fstat(file.fd, &st) != 0) fail("cannot stat " + path.string());
    if (!S_ISREG(st.st_mode)) throw std::runtime_error("not a regular file: " + path.string());
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > limit)
        throw std::runtime_error("file exceeds byte limit: " + path.string());
    std::string result;
    char buffer[8192];
    for (;;) {
        const ssize_t n = ::read(file.fd, buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) fail("cannot read " + path.string());
        if (!n) break;
        if (result.size() + static_cast<size_t>(n) > limit) throw std::runtime_error("file grew beyond byte limit");
        result.append(buffer, static_cast<size_t>(n));
    }
    return result;
}
void write_private_atomic(const fs::path& path, const std::string& text) {
    // Pin every parent and use the same fd for creation, rename and fsync.
    // Root '/' is only a traversal anchor, not an authorization/sandbox.
    write_workspace_text(fs::path("/"), fs::absolute(path).string(), text);
}

namespace {
struct WorkspaceNames {
    fs::path root;
    std::vector<std::string> parts;
};
WorkspaceNames workspace_names(const fs::path& root, const std::string& input, bool allow_root = false) {
    if (root.string().find('\0') != std::string::npos || input.find('\0') != std::string::npos)
        throw std::runtime_error("NUL in path");
    // Never canonicalize the target: that would turn a link into a permitted name.
    const fs::path path(input);
    for (const auto& part : path)
        if (part == "..") throw std::runtime_error("'..' is forbidden in workspace paths");
    WorkspaceNames names{fs::absolute(root).lexically_normal(), {}};
    fs::path relative = path;
    if (path.is_absolute()) {
        auto r = names.root.begin(), p = path.begin();
        for (; r != names.root.end(); ++r) {
            if (*r == "." || r->empty()) continue;
            while (p != path.end() && (*p == "." || p->empty())) ++p;
            if (p == path.end() || *r != *p++) throw std::runtime_error("path is outside workspace");
        }
        relative.clear();
        for (; p != path.end(); ++p) relative /= *p;
    }
    for (const auto& part : relative)
        if (part != "." && !part.empty()) names.parts.push_back(part.string());
    if (!allow_root && names.parts.empty()) throw std::runtime_error("workspace root is forbidden");
    return names;
}
Fd open_directory(int parent, const std::string& name, bool create = false) {
    int fd = ::openat(parent, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0 && errno == ENOENT && create) {
        if (::mkdirat(parent, name.c_str(), 0700) != 0 && errno != EEXIST) fail("cannot create workspace directory");
        fd = ::openat(parent, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    }
    if (fd < 0) fail("cannot open workspace directory " + name);
    return Fd{fd};
}
Fd open_root(const fs::path& root) {
    // Walk even root's ancestors without following links, then retain the fd.
    Fd dir{::open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)};
    if (dir.fd < 0) fail("cannot open filesystem root");
    for (const auto& part : root.relative_path())
        if (part != "." && !part.empty()) dir = open_directory(dir.fd, part.string());
    return dir;
}
void private_dir(const fs::path& root) {
    if (root.string().find('\0') != std::string::npos || root == root.root_path())
        throw std::runtime_error("invalid private directory");
    // Create/open each component relative to its pinned parent, never chmod a
    // pathname whose validation can race a symlink replacement.
    Fd dir{::open("/", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)};
    if (dir.fd < 0) fail("cannot open filesystem root");
    for (const auto& part : root.relative_path())
        if (part != "." && !part.empty()) dir = open_directory(dir.fd, part.string(), true);
    struct stat st{};
    if (::fstat(dir.fd, &st) != 0) fail("cannot stat private directory");
    if (!S_ISDIR(st.st_mode) || st.st_uid != ::geteuid())
        throw std::runtime_error("private directory must be owned by the current user");
    if (::fchmod(dir.fd, 0700) != 0) fail("cannot protect private directory");
}
struct FileLease final : SessionLease {
    Fd directory;
    Fd lock;
    FileLease(Fd parent, Fd file) : directory(std::move(parent)), lock(std::move(file)) {}
    // Closing the exact locked descriptor releases flock. Never unlink a lock:
    // unlink/recreate would permit two processes to lock different identities.
};
Fd open_parent(const WorkspaceNames& names, bool create = false) {
    Fd dir = open_root(names.root);
    for (size_t i = 0; i + 1 < names.parts.size(); ++i)
        dir = open_directory(dir.fd, names.parts[i], create);
    return dir;
}
uintmax_t remove_at(int parent, const std::string& name, bool recursive, bool& mutated) {
    struct stat st{};
    if (::fstatat(parent, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) fail("cannot stat workspace entry");
    uintmax_t count = 1;
    if (S_ISDIR(st.st_mode) && recursive) {
        Fd dir = open_directory(parent, name);
        struct stat opened{};
        if (::fstat(dir.fd, &opened) != 0) fail("cannot stat workspace directory");
        if (st.st_dev != opened.st_dev || st.st_ino != opened.st_ino)
            throw std::runtime_error("workspace directory changed during deletion");
        // fdopendir owns this descriptor; retain dir for child unlinkat calls.
        Fd copy{::fcntl(dir.fd, F_DUPFD_CLOEXEC, 0)};
        if (copy.fd < 0) fail("cannot duplicate workspace directory");
        DIR* stream = ::fdopendir(copy.fd);
        if (!stream) fail("cannot enumerate workspace directory");
        copy.fd = -1;
        std::unique_ptr<DIR, int(*)(DIR*)> entries(stream, ::closedir);
        for (;;) {
            errno = 0;
            auto* entry = ::readdir(entries.get());
            if (!entry) { if (errno) fail("cannot enumerate workspace directory"); break; }
            std::string child(entry->d_name);
            if (child != "." && child != "..") count += remove_at(dir.fd, child, true, mutated);
        }
        struct stat current{};
        if (::fstatat(parent, name.c_str(), &current, AT_SYMLINK_NOFOLLOW) != 0) fail("cannot stat workspace entry");
        if (current.st_dev != opened.st_dev || current.st_ino != opened.st_ino)
            throw std::runtime_error("workspace directory changed during deletion");
    }
    // Links (including dangling links) are unlinked, not opened or traversed.
    if (::unlinkat(parent, name.c_str(), S_ISDIR(st.st_mode) ? AT_REMOVEDIR : 0) != 0)
        fail("cannot delete workspace entry");
    mutated = true;
    return count;
}
} // namespace
fs::path workspace_path(const fs::path& root, const std::string& input) {
    auto names = workspace_names(root, input, true);
    Fd dir = open_root(names.root);
    fs::path result = names.root;
    bool missing = false;
    for (size_t i = 0; i < names.parts.size(); ++i) {
        const auto& name = names.parts[i];
        result /= name;
        if (missing) continue;
        struct stat st{};
        if (::fstatat(dir.fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
            if (errno == ENOENT) { missing = true; continue; }
            fail("cannot stat workspace path");
        }
        if (S_ISLNK(st.st_mode)) throw std::runtime_error("workspace symbolic links are forbidden");
        if (i + 1 < names.parts.size()) dir = open_directory(dir.fd, name);
    }
    return result;
}
std::string read_workspace_text(const fs::path& root, const std::string& input, size_t limit) {
    try {
        auto names = workspace_names(root, input);
        Fd parent = open_parent(names);
        Fd file{::openat(parent.fd, names.parts.back().c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)};
        if (file.fd < 0) fail("cannot read workspace file");
        struct stat st{};
        if (::fstat(file.fd, &st) != 0) fail("cannot stat workspace file");
        if (!S_ISREG(st.st_mode)) throw std::runtime_error("not a regular workspace file");
        if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > limit)
            throw std::runtime_error("workspace file exceeds byte limit");
        std::string text;
        char buffer[8192];
        for (;;) {
            const ssize_t n = ::read(file.fd, buffer, sizeof(buffer));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) fail("cannot read workspace file");
            if (!n) break;
            if (static_cast<size_t>(n) > limit - text.size()) throw std::runtime_error("workspace file grew beyond byte limit");
            text.append(buffer, static_cast<size_t>(n));
        }
        return text;
    } catch (const ToolError&) { throw; }
    catch (const std::exception& e) { throw ToolError(e.what(), 1, false); }
}
void write_workspace_text(const fs::path& root, const std::string& input, const std::string& text) {
    bool mutation_committed = false;
    try {
        auto names = workspace_names(root, input);
        Fd parent = open_parent(names, true);
        const auto& name = names.parts.back();
        struct stat st{};
        if (::fstatat(parent.fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
            if (!S_ISREG(st.st_mode)) throw std::runtime_error("write requires a regular workspace file or new path");
        } else if (errno != ENOENT) fail("cannot stat workspace file");
        const std::string temp = ".ai-base-tmp-" + make_id();
        Fd file{::openat(parent.fd, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600)};
        if (file.fd < 0) fail("cannot create workspace temporary file");
        bool renamed = false;
        try {
            size_t offset = 0;
            while (offset < text.size()) {
                const ssize_t n = ::write(file.fd, text.data() + offset, text.size() - offset);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) fail("cannot write workspace temporary file");
                offset += static_cast<size_t>(n);
            }
            if (::fsync(file.fd) != 0) fail("cannot sync workspace temporary file");
            if (::close(file.fd) != 0) { file.fd = -1; fail("cannot close workspace temporary file"); }
            file.fd = -1;
            // A raced final symlink is replaced itself; its target is never opened.
            if (::renameat(parent.fd, temp.c_str(), parent.fd, name.c_str()) != 0) fail("cannot replace workspace file");
            renamed = true; mutation_committed = true;
            if (::fsync(parent.fd) != 0) fail("cannot sync workspace parent directory");
        } catch (...) { if (!renamed) ::unlinkat(parent.fd, temp.c_str(), 0); throw; }
    } catch (const ToolError&) { throw; }
    catch (const std::exception& e) { throw ToolError(e.what(), 1, mutation_committed); }
}
uintmax_t remove_workspace_path(const fs::path& root, const std::string& input, bool recursive) {
    bool mutated = false;
    try {
        auto names = workspace_names(root, input);
        Fd parent = open_parent(names);
        return remove_at(parent.fd, names.parts.back(), recursive, mutated);
    } catch (const ToolError&) { throw; }
    catch (const std::exception& e) { throw ToolError(e.what(), 1, mutated); }
}

FileSessionStore::FileSessionStore(fs::path root) : root_(fs::absolute(std::move(root)).lexically_normal()) {
    private_dir(root_);
}
json FileSessionStore::load(const std::string& id) {
    if (!valid_name(id)) throw std::runtime_error("invalid session id");
    json session = json::parse(read_workspace_text(root_, id + ".json", 64 * 1024 * 1024));
    if (!session.is_object() || session.value("id", "") != id || !session.contains("messages") || !session["messages"].is_array())
        throw std::runtime_error("invalid session document");
    return session;
}
void FileSessionStore::save(const json& session) {
    if (!session.is_object() || !session.contains("id") || !session["id"].is_string() ||
        !valid_name(session["id"].get<std::string>()) || !session.contains("messages") || !session["messages"].is_array())
        throw std::runtime_error("invalid session document");
    const std::string serialized = session.dump(2) + "\n";
    if (serialized.size() > 64 * 1024 * 1024) throw std::runtime_error("session exceeds 64 MiB; old file retained");
    write_workspace_text(root_, session["id"].get<std::string>() + ".json", serialized);
}
std::unique_ptr<SessionLease> FileSessionStore::acquire(const std::string& id) {
    if (!valid_name(id)) throw std::runtime_error("invalid session id");
    Fd parent = open_root(root_);
    const std::string name = id + ".lock";
    Fd file{::openat(parent.fd, name.c_str(), O_RDWR | O_CREAT | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC, 0600)};
    if (file.fd < 0) fail("cannot open session lock");
    struct stat st{};
    if (::fstat(file.fd, &st) != 0) fail("cannot stat session lock");
    if (!S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || st.st_nlink != 1)
        throw std::runtime_error("session lock must be a private regular file");
    if (::flock(file.fd, LOCK_EX | LOCK_NB) != 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK)
            throw std::runtime_error("session is locked by another host");
        fail("cannot acquire session lock");
    }
    if (::fchmod(file.fd, 0600) != 0) fail("cannot protect session lock");
    struct stat named{};
    if (::fstatat(parent.fd, name.c_str(), &named, AT_SYMLINK_NOFOLLOW) != 0)
        fail("cannot verify session lock identity");
    if (!S_ISREG(named.st_mode) || named.st_dev != st.st_dev || named.st_ino != st.st_ino)
        throw std::runtime_error("session lock identity changed during acquire");
    return std::make_unique<FileLease>(std::move(parent), std::move(file));
}
} // namespace ai_base
