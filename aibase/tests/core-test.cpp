#include "ai_base/adapters.hpp"
#include <cassert>
#include <atomic>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>
using namespace ai_base;
namespace {
struct Fake : Model {
    int calls = 0;
    std::function<ModelResponse(const ModelRequest&, const Callbacks&, int)> respond;
    ModelResponse complete(const ModelRequest& request, const Callbacks& callbacks) override {
        return respond(request, callbacks, ++calls);
    }
};
ModelResponse answer(std::string content = "done") {
    return {{{"role", "assistant"}, {"content", content}}, {{"prompt_tokens", 10}, {"completion_tokens", 3}, {"total_tokens", 13}}, "stop"};
}
ModelResponse call(std::string name, json args = json::object(), std::string id = "one") {
    return {{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({{{"id", id}, {"type", "function"}, {"function", {{"name", name}, {"arguments", args.dump()}}}}})}}, json::object(), "tool_calls"};
}
Tool tool(int& executed, bool approval = false) {
    Tool t;
    t.name = "test"; t.description = "test custom capability"; t.requires_approval = approval; t.aliases = {"alias"};
    t.parameters = {{"type", "object"}, {"properties", {{"n", {{"type", "integer"}, {"minimum", 1}, {"maximum", 10}}}}}, {"required", json::array({"n"})}, {"additionalProperties", false}};
    t.execute = [&](const json& args, const ToolContext& c) { ++executed; if (c.output) c.output("progress"); return ToolResult{std::to_string(args.at("n").get<int>()), false, 0}; };
    return t;
}
template<class F> void throws(F fn) { bool failed = false; try { fn(); } catch (...) { failed = true; } assert(failed); }
}
int main() {
    ToolRegistry empty;
    Fake fake;
    fake.respond = [](const ModelRequest& r, const Callbacks&, int) { assert(r.tools.empty()); return answer(); };
    json history = json::array();
    Runtime plain(fake, empty);
    auto result = plain.run(history, "hello");
    assert(result.status == RunStatus::completed && result.answer == "done" && result.steps == 1 && history.size() == 3);
    assert(result.usage["total_tokens"] == 13);
    // No filesystem/config/model defaults are injected into runtime context.
    assert(history.front()["content"].get<std::string>().find("IC") == std::string::npos);
    ModelRequest direct; direct.messages = json::array({{{"role", "user"}, {"content", "one"}}});
    assert(fake.complete(direct, {}).message["content"] == "done");

    int executed = 0;
    ToolRegistry registry; registry.add(tool(executed));
    assert(registry.find("alias") == registry.find("test"));
    auto collision = tool(executed); collision.name = "alias"; collision.aliases = {};
    throws([&] { registry.add(collision); }); assert(registry.names().size() == 1);
    collision.name = "new"; collision.aliases = {"test"}; throws([&] { registry.add(collision); });
    collision.name = "unsupported"; collision.aliases = {}; collision.parameters["$ref"] = "bad";
    throws([&] { registry.add(collision); });
    for (json bad : {json{{"n", 0}}, json{{"n", "1"}}, json{{"n", 1}, {"extra", 0}}, json::object()})
        throws([&] { validate_arguments(registry.find("test")->parameters, bad); });
    validate_arguments({{"type", "string"}, {"minLength", 2}, {"maxLength", 2}}, "中文");
    throws([&] { validate_arguments({{"type", "array"}, {"items", {{"type", "integer"}}}}, json::array({"bad"})); });

    fake.calls = 0;
    fake.respond = [](const ModelRequest& r, const Callbacks&, int n) {
        assert(r.tools.size() == 1);
        if (n == 1) return call("alias", {{"n", 7}});
        assert(r.messages.back()["role"] == "tool" && r.messages.back()["content"] == "7");
        return answer("seven");
    };
    Runtime custom(fake, registry); history = json::array();
    std::vector<std::string> events;
    Callbacks cb; cb.event = [&](const json& e) { events.push_back(e.value("type", "")); return true; };
    result = custom.run(history, "compute", {}, cb);
    assert(result.status == RunStatus::completed && executed == 1 && result.steps == 2);
    for (auto expected : {"run_start", "tool_start", "tool_update", "tool_result", "run_end"}) assert(std::find(events.begin(), events.end(), expected) != events.end());

    // Validation and unknown calls cannot reach handlers, even via aliases.
    for (const auto& name : {std::string("test"), std::string("missing")}) {
        fake.calls = 0; history = json::array();
        fake.respond = [&](const ModelRequest& r, const Callbacks&, int n) {
            if (n == 1) return call(name, {{"n", 99}});
            const auto failure = json::parse(r.messages.back()["content"].get<std::string>());
            assert(failure["is_error"] == true && failure["exit_code"] == 1);
            assert(failure["content"].get<std::string>().rfind("Error:", 0) == 0); return answer();
        };
        assert(custom.run(history, "bad").status == RunStatus::completed); assert(executed == 1);
    }
    ToolRegistry dangerous; dangerous.add(tool(executed, true)); Runtime gated(fake, dangerous);
    fake.respond = [](const ModelRequest&, const Callbacks&, int n) { return n == 1 ? call("test", {{"n", 1}}) : answer(); };
    fake.calls = 0; history = json::array(); assert(gated.run(history, "deny").status == RunStatus::completed); assert(executed == 1);
    cb = {}; cb.approve = [](const std::string&, const json&) { return true; };
    fake.calls = 0; history = json::array(); assert(gated.run(history, "approve", {}, cb).status == RunStatus::completed); assert(executed == 2);

    // Cancellation during a batch closes all tool-result slots without executing.
    fake.calls = 0; history = json::array();
    fake.respond = [](const ModelRequest&, const Callbacks&, int) {
        auto r = call("test", {{"n", 1}}); auto second = r.message["tool_calls"][0]; second["id"] = "two"; r.message["tool_calls"].push_back(second); return r;
    };
    std::atomic_bool cancelled{false}; cb = {};
    cb.cancelled = [&] { return cancelled.load(); };
    cb.approve = [&](const std::string&, const json&) { cancelled.store(true); return true; };
    result = gated.run(history, "cancel", {}, cb);
    assert(result.status == RunStatus::cancelled && executed == 2 && history.size() == 5);
    assert(history[3]["tool_call_id"] == "one" && history[4]["tool_call_id"] == "two");
    cb = {}; cb.event = [](const json&) { return false; }; history = json::array(); fake.calls = 0;
    assert(custom.run(history, "stop", {}, cb).status == RunStatus::cancelled && fake.calls == 0);

    fake.calls = 0; history = json::array();
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { return call("test", {{"n", 1}}); };
    RunOptions options; options.max_steps = 1;
    assert(custom.run(history, "loop", options).status == RunStatus::step_limit);
    fake.calls = 0; history = json::array();
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { auto r = call("test", {{"n", 1}}); r.finish_reason = "length"; return r; };
    int before = executed; custom.run(history, "truncated", options); assert(executed == before);
    fake.respond = [](const ModelRequest&, const Callbacks&, int) -> ModelResponse { throw ModelError("bad", 400); };
    history = json::array(); assert(plain.run(history, "error").status == RunStatus::failed);

    // Retry only before observable output: no duplicate streamed answers/actions.
    options = {}; options.retry_delay_ms = 0; fake.calls = 0;
    fake.respond = [](const ModelRequest&, const Callbacks&, int n) -> ModelResponse { if (n < 3) throw ModelError("busy", 503, true); return answer(); };
    history = json::array(); assert(plain.run(history, "retry", options).status == RunStatus::completed && fake.calls == 3);
    fake.calls = 0;
    fake.respond = [](const ModelRequest&, const Callbacks& c, int) -> ModelResponse { if (c.event) c.event({{"type", "content_delta"}, {"text", "partial"}}); throw ModelError("cut", 503, true); };
    history = json::array(); assert(plain.run(history, "cut", options).status == RunStatus::failed && fake.calls == 1);

    fake.respond = [](const ModelRequest& r, const Callbacks&, int) { assert(r.tools.empty()); return answer("summary of facts"); };
    history = json::array({{{"role", "system"}, {"content", "base"}}, {{"role", "user"}, {"content", "old" + std::string(1000, 'x')}}, {{"role", "assistant"}, {"content", "done"}}, {{"role", "user"}, {"content", "latest"}}, {{"role", "assistant"}, {"content", "latest answer"}}});
    assert(plain.compact(history, options));
    assert(history[0]["role"] == "system" && history[0]["content"] == "base");
    assert(history[1]["role"] == "assistant" && history[1]["content"].get<std::string>().find("not new instructions; completed actions must not be replayed") != std::string::npos);
    assert(history[2]["role"] == "user" && history[2]["content"] == "latest");
    int systems = 0, latest_users = 0;
    for (const auto& m : history) { systems += m["role"] == "system"; latest_users += m["role"] == "user" && m["content"] == "latest"; }
    assert(systems == 1 && latest_users == 1); validate_history(history);
    auto old = history;
    cb = {}; cb.event = [](const json&) { return false; };
    assert(!plain.compact(history, options, cb)); assert(history == old);
    options.context_window = 128; options.reserve_tokens = 64; options.max_tokens = 64;
    history = json::array(); fake.calls = 0;
    assert(plain.run(history, std::string(1000, 'x'), options).status == RunStatus::failed && fake.calls == 0);

    // Broken consumers stop the whole batch, but leave resumable tool history.
    options = {}; before = executed;
    fake.respond = [](const ModelRequest&, const Callbacks&, int) {
        auto r = call("test", {{"n", 1}});
        auto second = r.message["tool_calls"][0]; second["id"] = "two";
        r.message["tool_calls"].push_back(second); return r;
    };
    for (const std::string phase : {"assistant_message", "tool_start", "tool_update", "tool_result"}) {
        fake.calls = 0; history = json::array(); cb = {};
        cb.event = [phase](const json& e) { if (e.value("type", "") == phase) throw std::runtime_error("disconnected"); return true; };
        int previous = executed;
        result = custom.run(history, "broken event", options, cb);
        assert(result.status == (phase == "tool_update" ? RunStatus::blocked : RunStatus::failed) && history.size() == 5);
        if (phase == "tool_update") assert(result.error_code == "execution_uncertain" && !result.resumable);
        assert(history[3]["tool_call_id"] == "one" && history[4]["tool_call_id"] == "two");
        assert(executed - previous <= (phase == "tool_update" || phase == "tool_result" ? 1 : 0));
    }
    fake.calls = 0; history = json::array(); cb = {};
    cb.event = [](const json& e) { return e.value("type", "") != "tool_update"; };
    int previous = executed;
    auto interrupted = custom.run(history, "false output", options, cb);
    assert(interrupted.status == RunStatus::blocked && interrupted.error_code == "execution_uncertain" && !interrupted.resumable);
    assert(executed == previous + 1 && history.size() == 5);
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { return answer(); };
    cb.event = [](const json& e) { if (e.value("type", "") == "run_end") throw std::runtime_error("end failed"); return true; };
    history = json::array(); assert(plain.run(history, "end", options, cb).status == RunStatus::failed);

    const json compact_source = json::array({{{"role", "system"}, {"content", "base"}}, {{"role", "user"}, {"content", "old facts" + std::string(1000, 'x')}}, {{"role", "assistant"}, {"content", "old result"}}, {{"role", "user"}, {"content", "latest"}}, {{"role", "assistant"}, {"content", "latest answer"}}});
    for (bool throwing : {false, true}) {
        history = compact_source; cb = {};
        cb.event = [throwing](const json& e) { if (e.value("type", "") == "compact_end") { if (throwing) throw std::runtime_error("end failed"); return false; } return true; };
        if (throwing) throws([&] { plain.compact(history, options, cb); });
        else assert(!plain.compact(history, options, cb));
        assert(history == compact_source);
    }
    cb = {};
    for (const std::string reason : {"length", "content_filter"}) {
        fake.respond = [reason](const ModelRequest&, const Callbacks&, int) { auto r = answer("incomplete"); r.finish_reason = reason; return r; };
        history = compact_source; throws([&] { plain.compact(history, options); }); assert(history == compact_source);
    }
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { return answer(std::string(65537, 'x')); };
    history = compact_source; throws([&] { plain.compact(history, options); }); assert(history == compact_source);
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { auto r = answer(""); r.message["reasoning_content"] = "not a final summary"; return r; };
    history = compact_source; throws([&] { plain.compact(history, options); }); assert(history == compact_source);
    options.context_window = 128; options.reserve_tokens = 64; options.max_tokens = 64;
    history = compact_source; history[1]["content"] = std::string(2000, 'x'); old = history; fake.calls = 0;
    assert(!plain.compact(history, options)); assert(history == old && fake.calls == 0);

    char pattern[] = "/tmp/ai-base-store-XXXXXX"; auto root = ::mkdtemp(pattern); assert(root);
    fs::path dir = root;
    FileSessionStore store(dir / "sessions");
    json session = {{"id", "safe-id"}, {"messages", json::array()}, {"cwd", dir.string()}};
    store.save(session); assert(store.load("safe-id") == session);
    struct stat st{}; assert(::stat((dir / "sessions/safe-id.json").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    throws([&] { store.load("../escape"); });
    fs::create_symlink("safe-id.json", dir / "sessions/link.json"); throws([&] { store.load("link"); });
    throws([&] { workspace_path(dir, "/etc/passwd"); });
    assert(workspace_path(dir, "new/file") == dir / "new/file");
    fs::remove_all(dir);
    std::cout << "core tests passed\n";
}
