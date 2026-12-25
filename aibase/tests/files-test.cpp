#include "ai_base/adapters.hpp"
#include <cassert>
#include <fcntl.h>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>
#ifdef AI_BASE_TEST_WRAP_OPENAT
#include <cstdarg>
// Optional deterministic syscall-boundary tests: compile with
// -DAI_BASE_TEST_WRAP_OPENAT -Wl,--wrap=openat. No sleeps or racing threads.
static std::function<void(const std::string&, int, int)> after_open;
extern "C" int __real_openat(int, const char*, int, ...);
extern "C" int __wrap_openat(int parent, const char* name, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list args; va_start(args, flags); mode = va_arg(args, int); va_end(args);
    }
    int fd = __real_openat(parent, name, flags, mode);
    if (fd >= 0 && after_open) after_open(name, flags, fd);
    return fd;
}
#endif
using namespace ai_base;
namespace {
struct Temp {
    fs::path root;
    Temp() { char name[] = "/tmp/ai-base-files-XXXXXX"; auto p = ::mkdtemp(name); assert(p); root = p; }
    ~Temp() { std::error_code ec; fs::remove_all(root, ec); }
};
template<class F> void throws(F f) {
    bool failed = false;
    try { f(); } catch (const std::exception&) { failed = true; }
    assert(failed);
}
}
int main() {
    Temp temp, outside;
    const auto root = temp.root;
    write_workspace_text(outside.root, "secret", "outside");
    write_workspace_text(root, "new/parents/file", "hello");
    assert(read_workspace_text(root, "new/parents/file", 5) == "hello");
    assert(read_workspace_text(root, (root / "new/parents/file").string()) == "hello");
    assert(workspace_path(root, "not/created") == root / "not/created");
    assert(workspace_path(root, ".") == root);
    throws([&] { read_workspace_text(root, "new/parents/file", 4); });
    struct stat st{};
    assert(::stat((root / "new/parents/file").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    write_workspace_text(root, "new/parents/file", "replaced");
    assert(read_workspace_text(root, "new/parents/file") == "replaced");

    for (const auto& path : std::vector<std::string>{"", ".", "./", root.string(), root.string() + "/",
            "..", "../secret", "new/../../secret", "new/../file", outside.root.string() + "/secret",
            root.string() + "-sibling/file", std::string("new\0/secret", 11)}) {
        throws([&] { read_workspace_text(root, path); });
        throws([&] { write_workspace_text(root, path, "bad"); });
        throws([&] { remove_workspace_path(root, path, true); });
    }
    // Both escaping and in-workspace links are forbidden for read/write.
    fs::create_directory_symlink(outside.root, root / "linked-parent");
    fs::create_symlink(outside.root / "secret", root / "linked-file");
    fs::create_symlink(root / "new/parents/file", root / "internal-link");
    fs::create_symlink("missing", root / "dangling");
    for (const auto& path : {"linked-parent/secret", "linked-parent/new/file", "linked-file", "internal-link", "dangling"}) {
        throws([&] { read_workspace_text(root, path); });
        throws([&] { write_workspace_text(root, path, "bad"); });
        throws([&] { workspace_path(root, path); });
    }
    throws([&] { remove_workspace_path(root, "linked-parent/secret", true); });
    assert(remove_workspace_path(root, "linked-file", true) == 1);
    assert(remove_workspace_path(root, "linked-parent", true) == 1);
    assert(remove_workspace_path(root, "dangling") == 1);
    assert(read_workspace_text(outside.root, "secret") == "outside");
    assert(!fs::exists(outside.root / "new"));

    write_workspace_text(root, "tree/a/b", "data");
    fs::create_directory_symlink(outside.root, root / "tree/link");
    fs::create_symlink(outside.root / "secret", root / "tree/file-link");
    throws([&] { remove_workspace_path(root, "tree"); });
    assert(remove_workspace_path(root, "tree", true) == 5); // tree, a, b, two links
    assert(read_workspace_text(outside.root, "secret") == "outside");
    assert(!fs::exists(root / "tree"));
    throws([&] { write_workspace_text(root, "new", "bad"); });
    assert(::mkfifo((root / "fifo").c_str(), 0600) == 0);
    throws([&] { read_workspace_text(root, "fifo"); }); // must not block
    throws([&] { write_workspace_text(root, "fifo", "bad"); });
    assert(remove_workspace_path(root, "fifo") == 1);

    // Deterministically recreate the old validation/reopen window.
    write_workspace_text(root, "swapped/secret", "inside");
    const auto validated = workspace_path(root, "swapped/secret");
    fs::rename(root / "swapped", root / "saved");
    fs::create_directory_symlink(outside.root, root / "swapped");
    throws([&] { read_workspace_text(root, validated.string()); });
    throws([&] { write_workspace_text(root, validated.string(), "bad"); });
    throws([&] { remove_workspace_path(root, validated.string(), true); });
    assert(read_workspace_text(outside.root, "secret") == "outside");
    assert(read_workspace_text(root, "saved/secret") == "inside");
    fs::create_directory_symlink(root, outside.root / "root-link");
    throws([&] { read_workspace_text(outside.root / "root-link", "saved/secret"); });
    throws([&] { write_workspace_text(outside.root / "root-link", "bad", "bad"); });
    throws([&] { remove_workspace_path(outside.root / "root-link", "saved/secret"); });
    throws([&] { read_workspace_text(outside.root, "root-link/saved/secret"); });
    throws([&] { write_workspace_text(root / "absent-root", "new/file", "bad"); });
    assert(!fs::exists(root / "absent-root"));

    // Ordinary read_text must still accept /proc/self/fd (used by process tools).
    int fd = ::open((outside.root / "secret").c_str(), O_RDONLY | O_CLOEXEC);
    assert(fd >= 0);
    assert(read_text("/proc/self/fd/" + std::to_string(fd)) == "outside");
    ::close(fd);
#ifdef AI_BASE_TEST_WRAP_OPENAT
    // Swap a parent to an escaping link AFTER openat returns its directory fd.
    // Each operation must continue on that exact pinned directory, not the link.
    for (const std::string operation : {"read", "write", "delete"}) {
        write_workspace_text(root, "race/secret", "pinned");
        bool swapped = false;
        after_open = [&](const std::string& name, int flags, int) {
            if (name != "race" || !(flags & O_DIRECTORY) || swapped) return;
            swapped = true;
            fs::rename(root / "race", root / "pinned");
            fs::create_directory_symlink(outside.root, root / "race");
        };
        if (operation == "read") assert(read_workspace_text(root, "race/secret") == "pinned");
        if (operation == "write") write_workspace_text(root, "race/secret", "updated");
        if (operation == "delete") assert(remove_workspace_path(root, "race/secret") == 1);
        after_open = {};
        assert(swapped && read_workspace_text(outside.root, "secret") == "outside");
        if (operation == "write") assert(read_workspace_text(root, "pinned/secret") == "updated");
        if (operation == "delete") assert(!fs::exists(root / "pinned/secret"));
        assert(remove_workspace_path(root, "race") == 1);
        remove_workspace_path(root, "pinned", true);
    }
    // Final file identity is pinned too: replacing its name cannot alter a read.
    write_workspace_text(root, "identity", "original");
    bool swapped_file = false;
    after_open = [&](const std::string& name, int flags, int) {
        if (name != "identity" || (flags & O_DIRECTORY) || swapped_file) return;
        swapped_file = true;
        fs::rename(root / "identity", root / "old-identity");
        fs::create_symlink(outside.root / "secret", root / "identity");
    };
    assert(read_workspace_text(root, "identity") == "original");
    after_open = {};
    assert(swapped_file);
#endif
    for (const auto& entry : fs::directory_iterator(root))
        assert(entry.path().filename().string().find(".ai-base-tmp-") != 0);
    fs::create_directory_symlink(outside.root, root / "private-write-link");
    throws([&] { write_private_atomic(root / "private-write-link" / "private-secret", "must not escape"); });
    assert(!fs::exists(outside.root / "private-secret"));
    write_private_atomic(root / "new-private-parent" / "value", "private value");
    assert(read_workspace_text(root, "new-private-parent/value") == "private value");
    std::cout << "files tests passed\n";
}
