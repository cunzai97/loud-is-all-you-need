#include "ai_base/extensions.hpp"
#include "../extensions/detail.hpp"
#include "../examples/ic-agent/ic_tools.hpp"
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace ai_base;
namespace {
struct Temp {
    fs::path root;
    Temp() { char name[] = "/tmp/ai-base-extensions-XXXXXX"; auto p = ::mkdtemp(name); assert(p); root = p; }
    ~Temp() { std::error_code ec; fs::remove_all(root, ec); }
};
void put(const fs::path& p, const std::string& s, bool executable = false) {
    fs::create_directories(p.parent_path()); write_private_atomic(p, s);
    if (executable) assert(::chmod(p.c_str(), 0700) == 0);
}
template<class F> void throws(F f) { bool did = false; try { f(); } catch (const std::exception&) { did = true; } assert(did); }
json manifest(const std::string& name, const std::string& approval = "always") {
    return {{"name", name}, {"description", "test"}, {"command", "run"}, {"approval", approval},
        {"parameters", {{"type", "object"}, {"properties", json::object()}, {"additionalProperties", false}}}};
}
ToolResult call(const ToolRegistry& r, const std::string& name, json args, const ToolContext& c) {
    auto t = r.find(name); assert(t); return t->execute(args, c);
}
struct MemoryArtifacts : ArtifactStore {
    std::string content = "0123456789abcdefghij";
    size_t offset = 0, limit = 0;
    int reads = 0, saves = 0;
    bool fail = false, oversize = false;
    std::string save(const std::string& text) override { ++saves; content = text; return "test-id"; }
    std::string read(const std::string& id, size_t off, size_t count) override {
        ++reads; offset = off; limit = count;
        if (fail || id != "test-id") throw std::runtime_error("unknown artifact");
        if (oversize) return std::string(count + 1, 'x');
        return off >= content.size() ? "" : content.substr(off, count);
    }
};
void resource_policy_tests(const fs::path& root) {
    using namespace extension_detail;
    ToolContext c; c.cwd = root;
    c.max_output_bytes = 32; c.max_total_output_bytes = 110000;
    size_t streamed = 0;
    c.output = [&](const std::string& delta) { streamed += delta.size(); };
    ToolRegistry r; register_workspace_tools(r, true);
    for (auto name : {"read", "list", "grep"}) assert(!r.find(name)->side_effects);
    for (auto name : {"write", "replace", "delete"}) assert(r.find(name)->side_effects);
    const std::string large(100000, 'x');
    put(root / "large.txt", large);
    auto result = call(r, "read", {{"path", "large.txt"}}, c);
    assert(!result.is_error && !result.truncated && !result.execution_uncertain);
    assert(result.content == "1: " + large + '\n' && streamed <= c.max_output_bytes);
    streamed = 0;
    result = call(r, "grep", {{"path", "large.txt"}, {"query", "xxx"}}, c);
    assert(!result.is_error && !result.truncated && result.content.size() > 100000);
    assert(streamed <= c.max_output_bytes);
    for (size_t budget : {size_t{0}, size_t{1}, size_t{16}, size_t{65536}}) {
        c.max_total_output_bytes = budget; c.max_output_bytes = budget; streamed = 0;
        result = call(r, "read", {{"path", "large.txt"}}, c);
        assert(!result.is_error && result.truncated && !result.execution_uncertain);
        assert(result.content.size() <= budget && streamed <= budget);
    }
    c.max_total_output_bytes = 100000; c.max_output_bytes = 1024; streamed = 0;
    result = run_process("/bin/sh", "head -c 100000 /dev/zero; printf done", c, true);
    assert(result.is_error && result.truncated && result.execution_uncertain);
    assert(result.content.size() <= c.max_total_output_bytes && streamed <= c.max_output_bytes);
    c.max_total_output_bytes = 110000; streamed = 0;
    result = run_process("/bin/sh", "head -c 100000 /dev/zero; printf done", c, true);
    assert(!result.is_error && !result.truncated && !result.execution_uncertain);
    assert(result.content.size() == 100004 && result.content.substr(100000) == "done");
    assert(streamed == c.max_output_bytes && result.artifact_id.empty());
    c.max_total_output_bytes = 100000; streamed = 0;
    result = run_process("/bin/sh", "head -c 100000 /dev/zero", c, true);
    assert(!result.is_error && !result.truncated && result.content.size() == 100000);
    assert(streamed <= c.max_output_bytes);
    for (size_t budget : {size_t{0}, size_t{1}, size_t{16}}) {
        c.max_total_output_bytes = budget; c.max_output_bytes = budget; streamed = 0;
        result = run_process("/bin/sh", "printf overflow", c, true);
        if (budget < 8) assert(result.is_error && result.truncated && result.execution_uncertain);
        else assert(!result.is_error && !result.truncated);
        assert(result.content.size() <= budget && streamed <= budget);
    }
    c.max_output_bytes = 64; c.max_total_output_bytes = 100000; c.output = {};
    bool entered = false;
    auto throwing = guarded_tool("throwing", "test", object_schema(json::object()), false,
        [&](const json&, const ToolContext&) -> ToolResult { entered = true; throw std::runtime_error("after entering"); });
    assert(throwing.side_effects); // approval=never is not a read-only declaration
    result = throwing.execute({{"unexpected", true}}, c);
    assert(result.is_error && !result.execution_uncertain && !entered);
    result = throwing.execute(json::object(), c);
    assert(result.is_error && result.execution_uncertain && entered);
    auto cooperative = guarded_tool("cooperative", "test", object_schema(json::object()), false,
        [&](const json&, const ToolContext& ctx) -> ToolResult {
            entered = true;
            for (;;) { ctx.check(); std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        });
    entered = false;
    c.deadline = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
    result = cooperative.execute(json::object(), c);
    assert(result.is_error && !result.execution_uncertain && !entered);
    result = run_process("/bin/sh", "printf should-not-run", c, true);
    assert(result.is_error && result.exit_code == 124 && !result.execution_uncertain);
    c.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    result = cooperative.execute(json::object(), c);
    assert(result.is_error && result.execution_uncertain && entered);
    c.deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
    result = run_process("/bin/sh", "sleep 20 & wait", c, true);
    assert(result.is_error && result.exit_code == 124 && result.execution_uncertain);
    c.deadline = {};
    c.callbacks.cancelled = [] { return true; };
    result = run_process("/bin/sh", "printf should-not-run", c, true);
    assert(result.is_error && result.exit_code == 130 && !result.execution_uncertain);
    c.callbacks.cancelled = {};
    auto nonstandard = guarded_tool("nonstandard", "test", object_schema(json::object()), false,
        [](const json&, const ToolContext&) -> ToolResult { throw 42; });
    assert(nonstandard.execute(json::object(), c).execution_uncertain);
    auto read_failure = guarded_tool("read_failure", "test", object_schema(json::object()), false,
        [](const json&, const ToolContext&) -> ToolResult { throw std::runtime_error("read failed"); }, {}, false);
    assert(!read_failure.execute(json::object(), c).execution_uncertain);

    MemoryArtifacts store;
    ToolRegistry artifacts;
    register_artifact_tool(artifacts, store);
    assert(store.reads == 0 && store.saves == 0);
    assert(artifacts.find("artifact") && !artifacts.find("artifact")->requires_approval && !artifacts.find("artifact")->side_effects);
    c.max_output_bytes = 5; streamed = 0;
    c.output = [&](const std::string& delta) { streamed += delta.size(); };
    result = call(artifacts, "artifact", {{"id", "test-id"}, {"offset", 10}, {"limit", 5}}, c);
    assert(!result.is_error && result.content == "abcde" && !result.truncated);
    assert(store.offset == 10 && store.limit == 5 && streamed == 5);
    assert(call(artifacts, "artifact", {{"id", "test-id"}, {"offset", 20}}, c).content.empty());
    assert(store.limit == 5);
    int reads = store.reads;
    for (auto args : {json{{"id", "test-id"}, {"limit", 6}}, json{{"id", "test-id"}, {"offset", -1}}, json{{"id", "test-id"}, {"limit", 0}}})
        assert(call(artifacts, "artifact", args, c).is_error);
    assert(store.reads == reads);
    store.fail = true;
    result = call(artifacts, "artifact", {{"id", "test-id"}}, c);
    assert(result.is_error && !result.execution_uncertain);
    store.fail = false; store.oversize = true;
    assert(call(artifacts, "artifact", {{"id", "test-id"}}, c).is_error);
    assert(store.saves == 0); // only Runtime owns artifact persistence
    fs::remove(root / "large.txt");
}
}
int main() {
    Temp temp;
    ToolContext c; c.cwd = temp.root; c.timeout_seconds = 2;
    ToolRegistry readonly; assert(readonly.names().empty());
    register_workspace_tools(readonly);
    assert(readonly.find("read") && readonly.find("list") && readonly.find("grep"));
    assert(!readonly.find("write") && !readonly.find("delete"));
    assert(!readonly.find("read")->requires_approval);
    resource_policy_tests(temp.root);
    ToolRegistry edits; register_workspace_tools(edits, true);
    for (auto name : {"write", "replace", "delete"}) assert(edits.find(name)->requires_approval);
    assert(!call(edits, "write", {{"path", "file.txt"}, {"content", "error: ordinary text\nsecond\n"}}, c).is_error);
    assert(!call(edits, "read", {{"path", "file.txt"}}, c).is_error); // never infer errors from text
    assert(call(edits, "read", {{"path", "../outside"}}, c).is_error);
    assert(call(edits, "replace", {{"path", "file.txt"}, {"old_text", "missing"}, {"new_text", "new"}}, c).is_error);
    assert(!call(edits, "replace", {{"path", "file.txt"}, {"old_text", "second"}, {"new_text", "changed"}}, c).is_error);
    assert(call(edits, "grep", {{"query", "changed"}}, c).content.find("file.txt:2") != std::string::npos);
    assert(call(edits, "delete", {{"path", "."}, {"recursive", true}}, c).is_error);
    auto before = edits.names(); throws([&] { register_workspace_tools(edits); }); assert(edits.names() == before);
    register_shell_tool(edits); assert(edits.find("bash")->requires_approval && edits.find("shell"));
    assert(edits.find("bash")->side_effects);
    register_ask_tool(edits);
    auto questions = json{{"questions", json::array({{{"question", "Which?"}}})}};
    assert(call(edits, "ask", questions, c).is_error);
    c.callbacks.ask = [](const json&) { return "chosen"; };
    assert(call(edits, "ask", questions, c).content == "chosen");

    auto tools = temp.root / "tools";
    put(tools / "ok" / "tool.json", manifest("external").dump());
    put(tools / "ok" / "run", "#!/bin/sh\ncat\nprintf '\\nerror: not an execution failure\\n' >&2\n", true);
    ToolRegistry external; register_process_tools(external, tools);
    assert(external.find("external")->requires_approval && external.find("external")->side_effects);
    assert(!call(external, "external", json::object(), c).is_error);
    auto trusted = temp.root / "trusted-tools";
    put(trusted / "never" / "tool.json", manifest("trusted_external", "never").dump());
    put(trusted / "never" / "run", "#!/bin/sh\nexit 0\n", true);
    ToolRegistry trusted_registry; register_process_tools(trusted_registry, trusted);
    assert(!trusted_registry.find("trusted_external")->requires_approval && trusted_registry.find("trusted_external")->side_effects);
    put(tools / "broken" / "tool.json", "{malformed");
    ToolRegistry unchanged;
    throws([&] { register_process_tools(unchanged, tools); }); assert(unchanged.names().empty());
    fs::remove_all(tools / "broken");
    auto invalid = manifest("external"); invalid["command"] = "../run";
    put(tools / "broken" / "tool.json", invalid.dump());
    throws([&] { register_process_tools(unchanged, tools); });
    fs::remove_all(tools / "broken");
    put(tools / "duplicate" / "tool.json", manifest("external", "never").dump());
    put(tools / "duplicate" / "run", "#!/bin/sh\nexit 0\n", true);
    throws([&] { register_process_tools(unchanged, tools); }); assert(unchanged.names().empty());
    fs::remove_all(tools / "duplicate");
    fs::create_symlink("run", tools / "ok" / "linked");
    auto linked = manifest("linked"); linked["command"] = "linked";
    put(tools / "ok" / "tool.json", linked.dump());
    throws([&] { register_process_tools(unchanged, tools); });

    auto skills = temp.root / "skills";
    put(skills / "test" / "SKILL.md", "---\nname: Test\ndescription: A workflow\n---\nInstructions\n");
    put(skills / "test" / "references" / "note.txt", "reference");
    ToolRegistry sr;
    auto prompt = register_skill_tools(sr, skills); assert(prompt.find("test: A workflow") != std::string::npos);
    assert(call(sr, "skill", {{"name", "test"}}, c).content.find("Instructions") != std::string::npos);
    assert(call(sr, "skill_resource", {{"name", "test"}, {"path", "references/note.txt"}}, c).content == "reference");
    assert(!sr.find("skill")->side_effects && !sr.find("skill_resource")->side_effects);
    put(skills / "test" / "references" / "large.txt", std::string(100000, 's'));
    ToolContext resource_context = c;
    resource_context.max_output_bytes = 1024; resource_context.max_total_output_bytes = 110000;
    size_t resource_streamed = 0;
    resource_context.output = [&](const std::string& delta) { resource_streamed += delta.size(); };
    auto resource_result = call(sr, "skill_resource", {{"name", "test"}, {"path", "references/large.txt"}}, resource_context);
    assert(!resource_result.is_error && !resource_result.truncated && resource_result.content.size() == 100000 && resource_streamed == 1024);
    resource_context.max_total_output_bytes = 1024; resource_streamed = 0;
    resource_result = call(sr, "skill_resource", {{"name", "test"}, {"path", "references/large.txt"}}, resource_context);
    assert(!resource_result.is_error && resource_result.truncated && resource_result.content.size() <= 1024 && resource_streamed <= 1024);
    for (auto path : {"../file.txt", "/etc/passwd"}) assert(call(sr, "skill_resource", {{"name", "test"}, {"path", path}}, c).is_error);
    fs::create_symlink(temp.root / "file.txt", skills / "test" / "escape");
    assert(call(sr, "skill_resource", {{"name", "test"}, {"path", "escape"}}, c).is_error);
    fs::create_directory_symlink(temp.root, skills / "test" / "escape-dir");
    assert(call(sr, "skill_resource", {{"name", "test"}, {"path", "escape-dir/file.txt"}}, c).is_error);
    std::string nul("SKILL.md\0ignored", 16);
    assert(call(sr, "skill_resource", {{"name", "test"}, {"path", nul}}, c).is_error);

    size_t streamed = 0;
    c.output = [&](const std::string& delta) { streamed += delta.size(); };
    auto result = run_process("/bin/sh", "printf stdout; printf stderr >&2; exit 7", c, true);
    assert(result.is_error && result.exit_code == 7 && result.content == "stdoutstderr");
    // output-first child + large stdin would deadlock with blocking write-before-read.
    auto duplex = temp.root / "duplex";
    put(duplex, "#!/bin/sh\nhead -c 32768 /dev/zero | tr '\\000' x\nwc -c\n", true);
    result = run_process(duplex, json{{"data", std::string(512 * 1024, 'a')}}.dump(), c);
    assert(!result.is_error && result.content.size() > 32768);
    auto early = temp.root / "early"; put(early, "#!/bin/sh\nexit 0\n", true);
    result = run_process(early, std::string(1024 * 1024, 'a'), c); assert(!result.is_error); // SIGPIPE must not terminate host
    streamed = 0;
    result = run_process("/bin/sh", "head -c 1000000 /dev/zero", c, true);
    assert(result.is_error && result.content.size() <= 65536 && streamed <= 65536);
    assert(result.truncated && result.execution_uncertain);
    c.timeout_seconds = 1;
    c.side_effects = false;
    result = run_process("/bin/sh", "sleep 5", c, true);
    assert(result.is_error && result.exit_code == 124 && !result.execution_uncertain);
    c.side_effects = true;
    auto start = std::chrono::steady_clock::now();
    // Leader exits first but a descendant retains stdout: keep identity until cleanup.
    result = run_process("/bin/sh", "sleep 20 & exit 0", c, true);
    assert(result.is_error && result.exit_code == 124 && result.execution_uncertain);
    assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(3));
    c.callbacks.cancelled = [&] { return std::chrono::steady_clock::now() - start > std::chrono::milliseconds(100); };
    start = std::chrono::steady_clock::now();
    result = run_process("/bin/sh", "sleep 20 & wait", c, true); assert(result.is_error && result.exit_code == 130 && result.execution_uncertain);
    c.callbacks.cancelled = {};
    c.output = [](const std::string&) { throw std::runtime_error("client disconnected"); };
    result = run_process("/bin/sh", "echo ready; sleep 20", c, true); assert(result.is_error && result.execution_uncertain);
    c.output = {};
    // A host which auto-reaps children cannot safely provide PID/PGID ownership.
    // Test in an isolated child; never change the parent SDK host policy.
    pid_t policy_child = ::fork(); assert(policy_child >= 0);
    if (policy_child == 0) {
        struct sigaction action{}; action.sa_handler = SIG_IGN; ::sigemptyset(&action.sa_mask);
        assert(::sigaction(SIGCHLD, &action, nullptr) == 0);
        ToolContext own = c; own.callbacks = {}; own.output = {};
        auto rejected = run_process("/bin/sh", "touch policy-should-not-run", own, true);
        assert(rejected.is_error && !rejected.execution_uncertain && !fs::exists(temp.root / "policy-should-not-run"));
        ::_exit(0);
    }
    int policy_status = 0; assert(::waitpid(policy_child, &policy_status, 0) == policy_child);
    assert(WIFEXITED(policy_status) && WEXITSTATUS(policy_status) == 0);
    int status; assert(::waitpid(-1, &status, WNOHANG) == -1 && errno == ECHILD); // no unreaped direct children

    ToolRegistry ic; register_ic_tools(ic);
    assert(ic.names().size() == 3 && !ic.find("hdl_outline")->requires_approval);
    put(temp.root / "design.sv", "module sample(input logic clk);\nendmodule\n");
    put(temp.root / "timing.rpt", "WNS -0.12\nerror: observed report evidence\n");
    assert(call(ic, "hdl_outline", {{"path", "design.sv"}}, c).content.find("module sample") != std::string::npos);
    auto metrics = call(ic, "report_metrics", {{"path", "timing.rpt"}}, c);
    assert(!metrics.is_error && metrics.content.find("WNS -0.12") != std::string::npos);
    assert(!call(ic, "ic_project_summary", json::object(), c).is_error);
    put(temp.root / "hostile.sv", "module " + std::string(1000000, 'a') + ";\nendmodule\n");
    auto inventory = call(ic, "ic_project_summary", json::object(), c);
    assert(!inventory.is_error && inventory.content.size() <= 65536);
    for (const auto& unit : json::parse(inventory.content).at("design_units")) assert(unit.get<std::string>().size() < 1024);
    std::cout << "extensions tests passed\n";
}
