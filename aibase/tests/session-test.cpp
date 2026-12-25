#include "ai_base/session.hpp"
#include "ai_base/adapters.hpp"
#include <cassert>
#include <condition_variable>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <set>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
using namespace ai_base;
namespace {
template<class F> void throws(F fn) {
    bool failed = false;
    try { fn(); } catch (const std::exception&) { failed = true; }
    assert(failed);
}
struct Temp {
    fs::path root;
    Temp() { char name[] = "/tmp/ai-base-session-XXXXXX"; auto* p = ::mkdtemp(name); assert(p); root = p; }
    ~Temp() { std::error_code ec; fs::remove_all(root, ec); }
};
ModelResponse answer(const std::string& text = "done") {
    return {{{"role", "assistant"}, {"content", text}}, {{"total_tokens", 3}}, "stop"};
}
ModelResponse tool_call() {
    return {{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
        {{"id", "one"}, {"type", "function"}, {"function", {{"name", "effect"}, {"arguments", "{}"}}}}
    })}}, json::object(), "tool_calls"};
}
struct Fake : Model {
    int calls = 0;
    std::function<ModelResponse(const ModelRequest&, const Callbacks&, int)> respond;
    ModelResponse complete(const ModelRequest& request, const Callbacks& callbacks) override {
        ++calls;
        return respond ? respond(request, callbacks, calls) : answer();
    }
};
struct FakeSessionStore : SessionStore {
    std::map<std::string, json> documents;
    std::set<std::string> held;
    int acquires = 0, saves = 0, fail_save = 0;
    bool fail_load = false, nonstandard_save_failure = false;
    std::function<void(const json&)> on_save;
    struct Lease final : SessionLease {
        FakeSessionStore& store;
        std::string id;
        Lease(FakeSessionStore& s, std::string name) : store(s), id(std::move(name)) {}
        ~Lease() override { store.held.erase(id); }
    };
    json load(const std::string& id) override {
        assert(held.count(id));
        if (fail_load) throw std::runtime_error("load rejected");
        return documents.at(id);
    }
    void save(const json& document) override {
        assert(held.count(document.at("id").get<std::string>()));
        ++saves;
        if (on_save) on_save(document);
        if (fail_save == saves) {
            if (nonstandard_save_failure) throw 7;
            throw std::runtime_error("disk full");
        }
        validate_history(document.at("messages"));
        documents[document.at("id").get<std::string>()] = document;
    }
    std::unique_ptr<SessionLease> acquire(const std::string& id) override {
        ++acquires;
        if (held.count(id)) throw std::runtime_error("busy");
        auto lease = std::make_unique<Lease>(*this, id);
        held.insert(id);
        return lease;
    }
};
size_t role_count(const json& messages, const std::string& role) {
    size_t count = 0;
    for (const auto& message : messages) if (message.value("role", "") == role) ++count;
    return count;
}
RunOptions options() {
    RunOptions opts;
    opts.cwd = "/explicit/virtual/workspace"; // Never opened by the core host.
    opts.auto_compact = false;
    opts.retry_attempts = 1;
    opts.retry_delay_ms = 0;
    return opts;
}
void session_lifecycle() {
    ToolRegistry empty;
    Fake fake;
    FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    auto initial = session.snapshot();
    assert(valid_name(initial["id"].get<std::string>()) && initial["state"] == "ready");
    assert(initial["cwd"] == "/explicit/virtual/workspace" && initial["messages"].empty());
    assert(store.acquires == 0 && store.saves == 0);
    initial["messages"].push_back({{"role", "user"}, {"content", "not shared"}});
    assert(session.snapshot()["messages"].empty());
    auto result = session.run("hello");
    assert(result.status == RunStatus::completed && result.answer == "done");
    auto saved = session.snapshot();
    const auto id = saved["id"].get<std::string>();
    assert(saved["state"] == "completed" && saved["last_run"]["status"] == "completed");
    assert(saved["last_run"]["resumable"] == false && store.documents.at(id) == saved);
    assert(store.saves == 2 && store.acquires == 1 && store.held.count(id));
    assert(role_count(saved["messages"], "user") == 1 && fake.calls == 1);
    result = session.resume();
    assert(result.status == RunStatus::blocked && !result.resumable && fake.calls == 1);
    assert(session.snapshot() == saved && store.saves == 2);
    session.restore(id); // Must reuse its current lock, not try to flock itself.
    assert(store.acquires == 1 && session.snapshot() == saved);

    fake.respond = [](const ModelRequest&, const Callbacks&, int) -> ModelResponse {
        throw ModelError("bad authentication", 401, false, ModelErrorKind::authentication);
    };
    result = session.run("failure");
    assert(result.status == RunStatus::failed);
    saved = session.snapshot();
    assert(saved["state"] == "failed" && saved["last_run"]["error"] == result.error);
    assert(store.documents.at(id) == saved);
    validate_history(saved["messages"]);

    fake.respond = {};
    Callbacks cancelled;
    cancelled.event = [](const json& event) { return event.value("type", "") != "user_message"; };
    const int calls_before = fake.calls;
    result = session.run("cancel", cancelled);
    assert(result.status == RunStatus::cancelled && fake.calls == calls_before);
    saved = session.snapshot();
    assert(saved["state"] == "cancelled" && store.documents.at(id) == saved);
    validate_history(saved["messages"]);

    // A custom store may opt out of cross-process locking, without opting out
    // of the AgentSession's own instance mutex.
    struct NoLeaseStore : SessionStore {
        json saved;
        json load(const std::string&) override { return saved; }
        void save(const json& value) override { saved = value; }
    } custom;
    AgentSession unlocked(fake, empty, options(), &custom);
    assert(unlocked.run("custom store").status == RunStatus::completed);
    assert(custom.saved["state"] == "completed");
    AgentSession memory_only(fake, empty, options());
    assert(memory_only.run("memory").status == RunStatus::completed);
    throws([&] { memory_only.restore("missing"); });
}
void interrupted_checkpoint() {
    ToolRegistry tools; Fake f; FakeSessionStore store;
    const json checkpoint = {{"id", "crashed"}, {"cwd", options().cwd.string()},
        {"state", "running"}, {"last_run", {{"status", "running"}, {"resumable", false}}},
        {"messages", json::array({{{"role", "system"}, {"content", "base"}},
            {{"role", "user"}, {"content", "original request"}}, tool_call().message,
            {{"role", "tool"}, {"tool_call_id", "one"}, {"content", "old completed operation"}}})}};
    store.documents["crashed"] = checkpoint;
    AgentSession session(f, tools, options(), &store); session.restore("crashed");
    for (const auto& prompt : {std::string(), std::string("new request")}) {
        const auto r = session.run(prompt);
        assert(r.status == RunStatus::blocked && r.error_code == "execution_interrupted" && !r.resumable);
        assert(session.snapshot() == checkpoint && store.documents["crashed"] == checkpoint);
    }
    assert(session.resume().error_code == "execution_interrupted");
    throws([&] { session.compact(); });
    throws([&] { session.reconcile("one", ToolResult{"confirmed"}); });
    assert(f.calls == 0 && store.saves == 0 && session.snapshot() == checkpoint);
}
void persistence() {
    ToolRegistry empty;
    Fake fake;
    FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    store.fail_save = 2; // Marker saves, but final completed checkpoint fails.
    auto result = session.run("finish then fail save");
    assert(fake.calls == 1 && result.status == RunStatus::failed);
    assert(result.error_code == "persistence" && !result.resumable);
    auto saved = session.snapshot();
    assert(saved["state"] == "failed" && saved["last_run"]["error_code"] == "persistence");
    assert(saved["last_run"]["execution_result"]["status"] == "completed");
    validate_history(saved["messages"]);
    assert(session.resume().status == RunStatus::blocked && fake.calls == 1);
    // The durable checkpoint is explicitly running, never stale resumable.
    assert(store.documents.at(saved["id"].get<std::string>())["state"] == "running");

    FakeSessionStore initial_failure;
    initial_failure.fail_save = 1;
    AgentSession prevented(fake, empty, options(), &initial_failure);
    result = prevented.run("must not reach model");
    assert(result.status == RunStatus::failed && result.error_code == "persistence");
    assert(fake.calls == 1 && prevented.snapshot()["messages"].empty());

    FakeSessionStore cancel_store;
    AgentSession cancelled(fake, empty, options(), &cancel_store);
    cancel_store.fail_save = 2;
    Callbacks cb; cb.cancelled = [] { return true; };
    result = cancelled.run("cancel-save", cb);
    assert(result.status == RunStatus::failed && result.error_code == "persistence");
    assert(cancelled.snapshot()["last_run"]["execution_result"]["status"] == "cancelled");
}
void continuation() {
    int effects = 0;
    ToolRegistry registry;
    Tool tool;
    tool.name = "effect"; tool.description = "deterministic fake side effect";
    tool.requires_approval = false;
    tool.execute = [&](const json&, const ToolContext&) {
        ++effects; ToolResult result; result.content = "recorded"; return result;
    };
    registry.add(tool);
    Fake fake;
    fake.respond = [](const ModelRequest& request, const Callbacks&, int call) {
        if (call == 1) return tool_call();
        assert(role_count(request.messages, "user") == 1);
        assert(role_count(request.messages, "tool") == 1);
        assert(request.messages.back()["role"] == "tool");
        return answer("continued");
    };
    auto opts = options(); opts.max_steps = 1;
    FakeSessionStore store;
    AgentSession session(fake, registry, opts, &store);
    auto result = session.run("perform once");
    assert(result.status == RunStatus::step_limit && result.resumable && effects == 1);
    auto saved = session.snapshot();
    assert(saved["last_run"]["resumable"] == true);
    result = session.resume();
    assert(result.status == RunStatus::completed && result.answer == "continued" && effects == 1);
    assert(role_count(session.snapshot()["messages"], "user") == 1);
    assert(role_count(session.snapshot()["messages"], "tool") == 1);
    assert(session.resume().status == RunStatus::blocked && fake.calls == 2);

    // Side-effect uncertainty must never become resumable merely because the
    // history was syntactically closed with an error result.
    ToolRegistry uncertain_registry;
    tool.execute = [&](const json&, const ToolContext&) {
        ++effects;
        ToolResult output;
        output.content = "unknown execution outcome"; output.is_error = true; output.exit_code = 1;
        output.execution_uncertain = true;
        return output;
    };
    uncertain_registry.add(tool);
    Fake uncertain;
    uncertain.respond = [](const ModelRequest&, const Callbacks&, int) { return tool_call(); };
    AgentSession stopped(uncertain, uncertain_registry, opts, &store);
    result = stopped.run("uncertain effect");
    assert(result.status != RunStatus::completed && !result.resumable);
    validate_history(stopped.snapshot()["messages"]);
    assert(stopped.resume().status == RunStatus::blocked && uncertain.calls == 1);

    // Restore an interrupted durable marker and refuse to infer a continuation.
    saved["id"] = "interrupted"; saved["state"] = "running";
    saved["last_run"] = {{"status", "running"}, {"resumable", false}};
    store.documents["interrupted"] = saved;
    session.restore("interrupted");
    assert(session.resume().status == RunStatus::blocked && fake.calls == 2);
}
void trusted_reconciliation() {
    int effects = 0;
    ToolRegistry registry;
    Tool tool; tool.name = "effect"; tool.description = "mutate then throw"; tool.requires_approval = false;
    tool.execute = [&](const json&, const ToolContext&) -> ToolResult {
        ++effects;
        throw std::runtime_error("lost response after mutation");
    };
    registry.add(tool);
    Fake fake;
    fake.respond = [](const ModelRequest& request, const Callbacks&, int call) {
        if (call == 1) return tool_call();
        assert(call == 2 && role_count(request.messages, "user") == 1);
        assert(role_count(request.messages, "tool") == 1);
        const auto confirmed = json::parse(request.messages.back()["content"].get<std::string>());
        assert(confirmed["host_confirmed"] == true && confirmed["status"] == "success");
        assert(confirmed["content"] == "mutation committed" && confirmed["execution_uncertain"] == false);
        return answer("confirmed completion");
    };
    FakeSessionStore store;
    AgentSession session(fake, registry, options(), &store);
    auto result = session.run("perform once");
    assert(result.status == RunStatus::blocked && result.error_code == "execution_uncertain" && !result.resumable);
    assert(effects == 1 && fake.calls == 1);
    const auto before = session.snapshot();
    assert(session.resume().status == RunStatus::blocked && fake.calls == 1 && effects == 1);
    const int saves = store.saves;
    ToolResult confirmed; confirmed.content = "mutation committed";
    throws([&] { session.reconcile("missing", confirmed); });
    throws([&] { session.reconcile("", confirmed); });
    ToolResult bad = confirmed; bad.execution_uncertain = true;
    throws([&] { session.reconcile("one", bad); });
    bad = confirmed; bad.content = std::string(1, '\xff');
    throws([&] { session.reconcile("one", bad); });
    assert(session.snapshot() == before && store.saves == saves && store.acquires == 1);

    bool recursive_checked = false;
    store.on_save = [&](const json& value) {
        assert(value["last_run"]["error_code"] == "reconciled");
        assert(session.run("recursive").error_code == "session_busy");
        assert(session.resume().error_code == "session_busy");
        throws([&] { session.reconcile("one", confirmed); });
        throws([&] { session.snapshot(); });
        throws([&] { session.compact(); });
        throws([&] { session.restore("other"); });
        recursive_checked = true;
    };
    session.reconcile("one", confirmed);
    store.on_save = {};
    const auto reconciled = session.snapshot();
    assert(recursive_checked && effects == 1 && fake.calls == 1 && store.saves == saves + 1);
    assert(reconciled["state"] == "failed" && reconciled["last_run"]["status"] == "failed");
    assert(reconciled["last_run"]["error_code"] == "reconciled" && reconciled["last_run"]["resumable"] == true);
    assert(reconciled["reconciliations"].size() == 1);
    assert(reconciled["reconciliations"][0]["previous_run"] == before["last_run"]);
    assert(reconciled["reconciliations"][0]["tool_call_id"] == "one");
    assert(reconciled["messages"].back()["_runtime"]["reconciliation"]["original_result"] == before["messages"].back());
    assert(store.documents.at(reconciled["id"].get<std::string>()) == reconciled);
    throws([&] { session.reconcile("one", confirmed); }); // Cannot confirm an already known result.
    assert(session.snapshot() == reconciled && store.saves == saves + 1);
    result = session.resume();
    assert(result.status == RunStatus::completed && result.answer == "confirmed completion");
    assert(effects == 1 && fake.calls == 2);
    assert(session.resume().status == RunStatus::blocked && fake.calls == 2);

    // Save failures leave the original unknown side effect, not the prepared
    // confirmation, in memory. Both standard and non-standard store exceptions
    // are explicit persistence failures; confirmation may be retried, not execution.
    for (bool nonstandard : {false, true}) {
        Fake failing;
        failing.respond = [](const ModelRequest&, const Callbacks&, int call) {
            return call == 1 ? tool_call() : answer();
        };
        FakeSessionStore failed_store;
        AgentSession stopped(failing, registry, options(), &failed_store);
        assert(stopped.run("unknown side effect").status == RunStatus::blocked);
        const auto unknown = stopped.snapshot();
        const int effects_before = effects;
        failed_store.fail_save = failed_store.saves + 1;
        failed_store.nonstandard_save_failure = nonstandard;
        throws([&] { stopped.reconcile("one", confirmed); });
        const auto failed = stopped.snapshot();
        assert(failed["messages"] == unknown["messages"]);
        assert(failed["messages"].back()["_runtime"]["execution_uncertain"] == true);
        assert(failed["state"] == "failed" && failed["last_run"]["error_code"] == "persistence");
        assert(failed["last_run"]["resumable"] == false);
        assert(failed["last_run"]["reconciliation_attempt"]["tool_call_id"] == "one");
        assert(!failed.contains("reconciliations"));
        assert(failed_store.documents.at(failed["id"].get<std::string>()) == unknown);
        assert(stopped.resume().status == RunStatus::blocked && failing.calls == 1 && effects == effects_before);
        if (nonstandard) {
            stopped.restore(failed["id"].get<std::string>());
            assert(stopped.resume().status == RunStatus::blocked && failing.calls == 1);
        }
        stopped.reconcile("one", confirmed);
        assert(stopped.resume().status == RunStatus::completed && failing.calls == 2 && effects == effects_before);
    }

    // The same trusted-host operation works with no persistence adapter.
    Fake memory_fake;
    memory_fake.respond = [](const ModelRequest&, const Callbacks&, int call) { return call == 1 ? tool_call() : answer(); };
    AgentSession memory(memory_fake, registry, options());
    assert(memory.run("in-memory uncertainty").status == RunStatus::blocked);
    const int effects_before = effects;
    memory.reconcile("one", confirmed);
    assert(memory_fake.calls == 1 && effects == effects_before);
    assert(memory.resume().status == RunStatus::completed && memory_fake.calls == 2 && effects == effects_before);
}
void reconciliation_remaining_hazards() {
    ToolRegistry empty; Fake fake; FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    const auto id = session.snapshot()["id"].get<std::string>();
    auto response = tool_call().message;
    response["_runtime"] = {{"finish_reason", "tool_calls"}, {"blocked", true}};
    auto second = response["tool_calls"][0]; second["id"] = "two";
    response["tool_calls"].push_back(second);
    const json unknown = {{"is_error", true}, {"execution_uncertain", true}, {"content", "unknown"}};
    json document = session.snapshot();
    document["messages"] = json::array({{{"role", "user"}, {"content", "batch"}}, response,
        {{"role", "tool"}, {"tool_call_id", "one"}, {"content", unknown.dump()}, {"_runtime", {{"execution_uncertain", true}}}},
        {{"role", "tool"}, {"tool_call_id", "two"}, {"content", unknown.dump()}, {"_runtime", {{"execution_uncertain", true}}}}}); // typed uncertainty for both calls
    document["state"] = "blocked";
    document["last_run"] = {{"status", "blocked"}, {"error_code", "execution_uncertain"}, {"resumable", false}};
    store.documents[id] = document;
    session.restore(id);
    ToolResult confirmed; confirmed.content = "actual success";
    session.reconcile("one", confirmed);
    assert(session.snapshot()["last_run"]["resumable"] == false);
    assert(session.resume().status == RunStatus::blocked && fake.calls == 0);
    session.reconcile("two", confirmed);
    assert(session.snapshot()["last_run"]["resumable"] == true);
    assert(session.resume().status == RunStatus::completed && fake.calls == 1);

    // Resolving an older unknown result does not clear a separate block in the
    // current real user turn, even if followed by an internal continuation user.
    document["messages"][1]["tool_calls"].erase(1);
    document["messages"].erase(3);
    document["messages"].push_back({{"role", "assistant"}, {"content", "filtered"},
        {"_runtime", {{"finish_reason", "content_filter"}, {"blocked", true}}}});
    document["messages"].push_back({{"role", "user"}, {"content", "internal continuation"},
        {"_runtime", {{"continuation", true}}}});
    store.documents[id] = document;
    session.restore(id);
    session.reconcile("one", confirmed);
    assert(session.snapshot()["last_run"]["resumable"] == false);
    assert(session.resume().status == RunStatus::blocked && fake.calls == 1);
    // Even a custom store's forged resumable bit cannot make an internal user
    // continuation into a fresh real turn, bypassing the separate filter block.
    auto forged = session.snapshot();
    forged["last_run"]["resumable"] = true;
    store.documents[id] = forged;
    session.restore(id);
    const int blocked_saves = store.saves;
    assert(session.resume().status == RunStatus::blocked && fake.calls == 1);
    assert(session.snapshot() == forged && store.saves == blocked_saves);

    // Starting a new real user does not hide a typed unknown result in
    // any older turn. The forged resumable bit must be rejected by the host
    // before it writes a running marker or calls Runtime/Model.
    document["messages"].push_back({{"role", "user"}, {"content", "new real turn"}});
    document["state"] = "failed";
    document["last_run"] = {{"status", "failed"}, {"resumable", true}};
    store.documents[id] = document;
    session.restore(id);
    const int saves = store.saves;
    assert(session.resume().status == RunStatus::blocked && fake.calls == 1);
    assert(session.snapshot() == document && store.saves == saves);
}
void resume_after_old_block() {
    for (bool cancelled : {false, true}) {
        ToolRegistry empty; Fake fake; FakeSessionStore store;
        fake.respond = [cancelled](const ModelRequest&, const Callbacks&, int call) -> ModelResponse {
            if (call == 1) { auto filtered = answer("refused"); filtered.finish_reason = "content_filter"; return filtered; }
            if (!cancelled && call == 2) throw ModelError("transient failure", 0, false, ModelErrorKind::transport);
            return answer("new turn completed");
        };
        AgentSession session(fake, empty, options(), &store);
        auto result = session.run("old filtered turn");
        assert(result.status == RunStatus::blocked && !result.resumable && fake.calls == 1);
        Callbacks cb;
        if (cancelled) cb.event = [](const json& event) { return event.value("type", "") != "user_message"; };
        result = session.run("new safe turn", cb);
        assert(result.status == (cancelled ? RunStatus::cancelled : RunStatus::failed));
        assert(result.resumable && session.snapshot()["last_run"]["resumable"] == true);
        const auto pending = session.snapshot();
        assert(pending["messages"][2]["_runtime"]["blocked"] == true); // Old diagnostic is retained.
        assert(role_count(pending["messages"], "user") == 2);
        const int model_calls = fake.calls;
        result = session.resume();
        assert(result.status == RunStatus::completed && result.answer == "new turn completed");
        assert(fake.calls == model_calls + 1 && role_count(session.snapshot()["messages"], "user") == 2);
    }
}
void reconcile_concurrent_owner() {
    ToolRegistry empty; Fake fake; FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    auto document = session.snapshot();
    auto response = tool_call().message;
    response["_runtime"] = {{"finish_reason", "tool_calls"}, {"blocked", true}};
    document["messages"] = json::array({{{"role", "user"}, {"content", "pending"}}, response,
        {{"role", "tool"}, {"tool_call_id", "one"}, {"content", "unknown"}, {"_runtime", {{"execution_uncertain", true}}}}});
    document["state"] = "blocked";
    document["last_run"] = {{"status", "blocked"}, {"resumable", false}};
    const auto id = document["id"].get<std::string>();
    store.documents[id] = document;
    session.restore(id);
    std::mutex gate; std::condition_variable changed;
    bool entered = false, released = false;
    store.on_save = [&](const json&) {
        std::unique_lock<std::mutex> lock(gate);
        entered = true; changed.notify_one();
        changed.wait(lock, [&] { return released; });
    };
    ToolResult confirmed; confirmed.content = "confirmed";
    std::thread confirmer([&] { session.reconcile("one", confirmed); });
    {
        std::unique_lock<std::mutex> lock(gate);
        changed.wait(lock, [&] { return entered; });
    }
    assert(session.run("racer").error_code == "session_busy");
    assert(session.resume().error_code == "session_busy");
    throws([&] { session.reconcile("one", confirmed); });
    throws([&] { session.snapshot(); });
    throws([&] { session.compact(); });
    throws([&] { session.restore("other"); });
    { std::lock_guard<std::mutex> lock(gate); released = true; }
    changed.notify_one(); confirmer.join();
    store.on_save = {};
    assert(fake.calls == 0 && session.snapshot()["last_run"]["resumable"] == true);
    assert(store.acquires == 1 && store.held.count(id));
}
void cancelled_batch() {
    int effects = 0;
    ToolRegistry registry;
    Tool tool; tool.name = "effect"; tool.description = "must not execute"; tool.requires_approval = false;
    tool.execute = [&](const json&, const ToolContext&) { ++effects; ToolResult result; result.content = "effect"; return result; };
    registry.add(tool);
    Fake fake;
    fake.respond = [](const ModelRequest& request, const Callbacks&, int call) {
        if (call == 1) {
            auto response = tool_call();
            auto second = response.message["tool_calls"][0]; second["id"] = "two";
            response.message["tool_calls"].push_back(second);
            return response;
        }
        assert(role_count(request.messages, "user") == 1 && role_count(request.messages, "tool") == 2);
        return answer();
    };
    FakeSessionStore store;
    AgentSession session(fake, registry, options(), &store);
    Callbacks cb; cb.event = [](const json& event) { return event.value("type", "") != "tool_start"; };
    auto result = session.run("cancel full batch", cb);
    assert(result.status == RunStatus::cancelled && result.resumable && effects == 0);
    auto snapshot = session.snapshot();
    assert(role_count(snapshot["messages"], "tool") == 2);
    validate_history(snapshot["messages"]);
    assert(store.documents.at(snapshot["id"].get<std::string>()) == snapshot);
    assert(session.resume().status == RunStatus::completed && effects == 0 && fake.calls == 2);

    Fake end_cancel;
    FakeSessionStore end_store;
    AgentSession final(end_cancel, registry, options(), &end_store);
    cb.event = [](const json& event) { return event.value("type", "") != "run_end"; };
    assert(final.run("cancel after completion", cb).status == RunStatus::cancelled);
    assert(final.resume().status == RunStatus::blocked && end_cancel.calls == 1);
}
void restore_rollback() {
    ToolRegistry empty; Fake fake; FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    assert(session.run("original").status == RunStatus::completed);
    const json before = session.snapshot();
    const std::string original = before["id"].get<std::string>();
    json loaded = before; loaded["id"] = "replacement"; loaded["cwd"] = "/new/explicit/cwd";
    store.documents["replacement"] = loaded;
    store.fail_load = true;
    throws([&] { session.restore("replacement"); });
    assert(session.snapshot() == before && store.held.count(original) && !store.held.count("replacement"));
    store.fail_load = false;
    for (int invalid = 0; invalid < 4; ++invalid) {
        auto bad = loaded;
        if (invalid == 0) bad["id"] = "wrong";
        if (invalid == 1) bad["cwd"] = 42;
        if (invalid == 2) bad["messages"].push_back({{"role", "tool"}, {"tool_call_id", "orphan"}, {"content", "bad"}});
        if (invalid == 3) bad["state"] = "unexpected";
        store.documents["replacement"] = bad;
        throws([&] { session.restore("replacement"); });
        assert(session.snapshot() == before && store.held.count(original) && !store.held.count("replacement"));
    }
    throws([&] { session.restore("../escape"); });
    assert(session.snapshot() == before);
    store.documents["replacement"] = loaded;
    session.restore("replacement");
    assert(session.snapshot() == loaded && !store.held.count(original) && store.held.count("replacement"));
    fake.respond = [](const ModelRequest& request, const Callbacks&, int) {
        assert(request.messages.back()["content"] == "after restore");
        return answer();
    };
    assert(session.run("after restore").status == RunStatus::completed);
    assert(session.snapshot()["cwd"] == "/new/explicit/cwd");
}
void fail_fast() {
    ToolRegistry empty; Fake fake; FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    bool checked = false;
    Callbacks cb;
    cb.event = [&](const json& event) {
        if (event.value("type", "") == "run_start") {
            assert(session.run("recursive").error_code == "session_busy");
            assert(session.resume().error_code == "session_busy");
            throws([&] { session.compact(); });
            throws([&] { session.snapshot(); });
            throws([&] { session.restore("other"); });
            throws([&] { session.reconcile("one", ToolResult{}); });
            checked = true;
        }
        return true;
    };
    assert(session.run("outer", cb).status == RunStatus::completed && checked && fake.calls == 1);
    std::mutex gate;
    std::condition_variable changed;
    bool entered = false, released = false;
    fake.respond = [&](const ModelRequest&, const Callbacks&, int) {
        std::unique_lock<std::mutex> lock(gate);
        entered = true; changed.notify_one();
        changed.wait(lock, [&] { return released; });
        return answer();
    };
    RunResult background;
    std::thread runner([&] { background = session.run("concurrent owner"); });
    {
        std::unique_lock<std::mutex> lock(gate);
        changed.wait(lock, [&] { return entered; });
    }
    assert(session.run("racer").status == RunStatus::blocked);
    assert(session.resume().error_code == "session_busy");
    throws([&] { session.compact(); });
    throws([&] { session.snapshot(); });
    throws([&] { session.restore("other"); });
    throws([&] { session.reconcile("one", ToolResult{}); });
    { std::lock_guard<std::mutex> lock(gate); released = true; }
    changed.notify_one(); runner.join();
    assert(background.status == RunStatus::completed);
}
void compact_session() {
    ToolRegistry empty; Fake fake; FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    assert(session.run(std::string(4000, 'a')).status == RunStatus::completed);
    assert(session.run("second").status == RunStatus::completed);
    const json before = session.snapshot();
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { return answer("summary"); };
    assert(session.compact());
    const json compacted = session.snapshot();
    validate_history(compacted["messages"]);
    assert(compacted["last_run"] == before["last_run"] && compacted["state"] == "completed");
    assert(store.documents.at(compacted["id"].get<std::string>()) == compacted);
    assert(store.acquires == 1);
    const int saves = store.saves;
    Callbacks cb; cb.event = [](const json&) { return false; };
    assert(!session.compact(cb));
    assert(session.snapshot() == compacted && store.saves == saves);
    // Supply another compressible old turn; a compact that cannot reduce a
    // short transcript must not be mistaken for a persistence-failure probe.
    assert(session.run(std::string(4000, 'b')).status == RunStatus::completed);
    assert(session.run("fourth").status == RunStatus::completed);
    store.fail_save = store.saves + 1;
    throws([&] { session.compact(); });
    assert(session.snapshot()["state"] == "failed");
    assert(session.snapshot()["last_run"]["error_code"] == "persistence");
    assert(session.resume().status == RunStatus::blocked);
}
void partial_compact_resume() {
    ToolRegistry empty; Fake fake; FakeSessionStore store;
    AgentSession session(fake, empty, options(), &store);
    assert(session.run(std::string(4000, 'x')).status == RunStatus::completed);
    const std::string prefix = "delivered " + std::string(1000, 'p');
    fake.respond = [&](const ModelRequest&, const Callbacks&, int) { auto r = answer(prefix); r.finish_reason = "length"; return r; };
    assert(session.run("current exact user request").status == RunStatus::partial);
    const json terminal = session.snapshot()["messages"].back();
    fake.respond = [](const ModelRequest&, const Callbacks&, int) { return answer("short summary"); };
    assert(session.compact() && session.snapshot()["messages"].back() == terminal);
    assert(session.snapshot()["last_run"]["resumable"] == true);
    fake.respond = [](const ModelRequest& r, const Callbacks&, int) {
        assert(r.messages.back()["content"].get<std::string>().find("Continue the incomplete") == 0);
        return answer(" tail");
    };
    auto resumed = session.resume(); assert(resumed.status == RunStatus::completed && resumed.answer == prefix + " tail");
}
void file_leases() {
    Temp temp, outside;
    FileSessionStore first(temp.root / "sessions");
    FileSessionStore second(temp.root / "sessions");
    auto lease = first.acquire("same");
    throws([&] { second.acquire("same"); });
    auto other = second.acquire("different"); assert(other);
    struct stat st{};
    assert(::stat((first.root() / "same.lock").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    assert(::stat(first.root().c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    const pid_t child = ::fork(); assert(child >= 0);
    if (child == 0) {
        bool conflict = false;
        try { second.acquire("same"); } catch (...) { conflict = true; }
        bool independent = false;
        try { independent = static_cast<bool>(second.acquire("child")); } catch (...) {}
        ::_exit(conflict && independent ? 0 : 1);
    }
    int status = 0;
    assert(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    lease.reset(); lease = second.acquire("same"); assert(lease);
    for (const auto& id : {"", "../escape", "a/b", "a.b"}) throws([&] { first.acquire(id); });
    write_workspace_text(outside.root, "secret", "outside");
    fs::create_symlink(outside.root / "secret", first.root() / "link.lock");
    throws([&] { first.acquire("link"); });
    assert(::mkfifo((first.root() / "fifo.lock").c_str(), 0600) == 0);
    throws([&] { first.acquire("fifo"); });
    fs::create_directory(first.root() / "directory.lock");
    throws([&] { first.acquire("directory"); });
    fs::create_hard_link(outside.root / "secret", first.root() / "hard.lock");
    throws([&] { first.acquire("hard"); });
    fs::create_directory_symlink(outside.root, temp.root / "linked");
    throws([&] { FileSessionStore rejected(temp.root / "linked" / "new"); });
    assert(!fs::exists(outside.root / "new"));
    // File-backed AgentSession retains the lease and can restore itself.
    Fake fake; ToolRegistry empty;
    std::string id;
    {
        AgentSession session(fake, empty, options(), &first);
        assert(session.run("file-backed").status == RunStatus::completed);
        id = session.snapshot()["id"].get<std::string>();
        throws([&] { second.acquire(id); });
        session.restore(id);
        assert(session.snapshot()["state"] == "completed");
    }
    auto released = second.acquire(id); assert(released);
}
void artifacts() {
    Temp temp, outside;
    FileArtifactStore store(temp.root / "artifacts");
    std::string text(130000, 'x'); text.replace(65530, 20, "abcdefghijklmnopqrst");
    const auto id = store.save(text);
    assert(valid_name(id));
    assert(store.read(id) == text.substr(0, 65536));
    assert(store.read(id, 65530, 20) == "abcdefghijklmnopqrst");
    assert(store.read(id, 65536) == text.substr(65536, 65536));
    assert(store.read(id, text.size() - 3, 20) == "xxx");
    assert(store.read(id, text.size(), 20).empty());
    assert(store.read(id, 1, 0).empty());
    assert(store.read(store.save("")).empty());
    struct stat st{};
    assert(::stat((temp.root / "artifacts" / (id + ".artifact")).c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    assert(::stat((temp.root / "artifacts").c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    throws([&] { store.read(id, 0, 65537); });
    throws([&] { store.read(id, std::numeric_limits<size_t>::max(), 1); });
    for (const auto& bad : std::vector<std::string>{"", "..", "../secret", "a/b", "/absolute", "a.b", std::string("a\0b", 3)})
        throws([&] { store.read(bad); });
    write_workspace_text(outside.root, "secret", "outside");
    fs::create_symlink(outside.root / "secret", temp.root / "artifacts" / "linked.artifact");
    throws([&] { store.read("linked"); });
    assert(::mkfifo((temp.root / "artifacts" / "fifo.artifact").c_str(), 0600) == 0);
    throws([&] { store.read("fifo"); });
    const std::string maximum(8 * 1024 * 1024, 'm');
    const auto max_id = store.save(maximum);
    assert(store.read(max_id, maximum.size() - 2, 2) == "mm");
    throws([&] { store.save(maximum + "x"); });
    write_workspace_text(temp.root / "artifacts", "oversize.artifact", maximum + "x");
    throws([&] { store.read("oversize"); });
    // A root changed to an escaping link must fail, not fall back to pathname IO.
    fs::rename(temp.root / "artifacts", temp.root / "original");
    fs::create_directory_symlink(outside.root, temp.root / "artifacts");
    throws([&] { store.save("must fail"); });
    throws([&] { store.read(id); });
    throws([&] { FileArtifactStore rejected(temp.root / "artifacts" / "new"); });
    assert(read_workspace_text(outside.root, "secret") == "outside");
    assert(!fs::exists(outside.root / "new"));
    assert(std::distance(fs::directory_iterator(outside.root), fs::directory_iterator{}) == 1);
}
} // namespace
int main() {
    session_lifecycle(); interrupted_checkpoint(); persistence(); continuation(); cancelled_batch(); restore_rollback();
    trusted_reconciliation(); reconciliation_remaining_hazards(); resume_after_old_block(); reconcile_concurrent_owner();
    fail_fast(); compact_session(); partial_compact_resume(); file_leases(); artifacts();
    std::cout << "session/artifact tests passed\n";
}
