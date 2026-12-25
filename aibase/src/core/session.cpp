#include "ai_base/session.hpp"
#include <algorithm>

namespace ai_base {
namespace {
// std::mutex is not recursive; avoid even try_lock on an already-owned mutex.
// The thread-local stack handles synchronous callbacks (including store/model
// callbacks), while try_lock handles another thread owning the same session.
thread_local std::vector<const AgentSession*> active_sessions;
class SessionOperation {
    std::unique_lock<std::mutex> lock_;
public:
    SessionOperation(const AgentSession* session, std::mutex& mutex)
        : lock_(mutex, std::defer_lock) {
        if (std::find(active_sessions.begin(), active_sessions.end(), session) != active_sessions.end()) return;
        if (lock_.try_lock()) active_sessions.push_back(session);
    }
    ~SessionOperation() { if (lock_.owns_lock()) active_sessions.pop_back(); }
    bool owns_lock() const { return lock_.owns_lock(); }
};
RunResult failure(const std::string& code, const std::string& error,
                  RunStatus status = RunStatus::failed) {
    RunResult result;
    result.status = status;
    result.error_code = code;
    result.error = error;
    return result;
}
json result_document(const RunResult& result) {
    return {{"status", status_name(result.status)}, {"answer", result.answer},
            {"error", result.error}, {"error_code", result.error_code},
            {"finish_reason", result.finish_reason}, {"resumable", result.resumable},
            {"steps", result.steps}, {"tool_calls", result.tool_calls}, {"usage", result.usage}};
}
void record(json& document, const RunResult& result) {
    document["state"] = status_name(result.status);
    document["last_run"] = result_document(result);
}
void persistence_failure(json& document, RunResult& result, const std::string& detail) {
    // A completed execution whose save failed must not become replayable. Keep
    // its outcome for diagnostics, but report the *operation* as persistence failed.
    const json execution = result_document(result);
    result.status = RunStatus::failed;
    result.error_code = "persistence";
    result.error = "session persistence failed: " + detail;
    result.resumable = false;
    record(document, result);
    document["last_run"]["execution_result"] = execution;
}
bool can_resume(const json& document) {
    const auto& state = document.at("state");
    if (!state.is_string()) return false;
    const std::string value = state.get<std::string>();
    if (value != "cancelled" && value != "step_limit" && value != "failed" &&
        value != "partial" && value != "blocked") return false;
    const auto found = document.find("last_run");
    if (found == document.end() || !found->is_object() ||
        found->value("status", std::string()) != value ||
        !found->contains("resumable") || !(*found)["resumable"].is_boolean() ||
        !(*found)["resumable"].get<bool>()) return false;
    return resumable_history(document.at("messages"));
}
void validate_document(const json& document, const std::string& id) {
    if (!document.is_object() || !document.contains("id") || !document["id"].is_string() ||
        document["id"].get<std::string>() != id || !valid_name(id) ||
        !document.contains("cwd") || !document["cwd"].is_string() ||
        document["cwd"].get<std::string>().empty() ||
        document["cwd"].get<std::string>().find('\0') != std::string::npos ||
        !document.contains("messages")) throw std::runtime_error("invalid session document");
    validate_history(document["messages"]);
    if (!document.contains("state") || !document["state"].is_string())
        throw std::runtime_error("session document has no lifecycle state");
    const std::string state = document["state"].get<std::string>();
    if (state != "ready" && state != "running" && state != "completed" &&
        state != "cancelled" && state != "step_limit" && state != "failed" &&
        state != "partial" && state != "blocked") throw std::runtime_error("invalid session state");
    if (state == "ready") {
        if (!document["messages"].empty() || document.value("last_run", json(nullptr)) != nullptr)
            throw std::runtime_error("invalid ready session");
    } else if (state != "running") {
        if (!document.contains("last_run") || !document["last_run"].is_object() ||
            document["last_run"].value("status", std::string()) != state ||
            !document["last_run"].contains("resumable") ||
            !document["last_run"]["resumable"].is_boolean())
            throw std::runtime_error("invalid session last_run");
        if (state == "completed" && document["last_run"]["resumable"].get<bool>())
            throw std::runtime_error("completed sessions cannot be resumed");
    }
}
// This durable marker precedes any model/tool execution. A crash cannot leave
// an older resumable checkpoint pretending that subsequent side effects are known.
bool begin_run(json& document, SessionStore* store, RunResult& result) {
    document["state"] = "running";
    document["last_run"] = {{"status", "running"}, {"resumable", false}};
    if (!store) return true;
    try { store->save(document); return true; }
    catch (const std::exception& e) { persistence_failure(document, result, e.what()); }
    catch (...) { persistence_failure(document, result, "store threw a non-standard exception"); }
    return false;
}
void check_history_or_rollback(json& document, const json& before, RunResult& result) {
    try { validate_history(document["messages"]); }
    catch (const std::exception& e) {
        document["messages"] = before;
        result = failure("history", std::string("runtime produced invalid history: ") + e.what());
    }
}
} // namespace

AgentSession::AgentSession(Model& model, const ToolRegistry& tools, RunOptions options, SessionStore* store)
    : runtime_(model, tools), options_(std::move(options)), store_(store),
      document_({{"id", make_id()}, {"cwd", options_.cwd.string()},
                 {"messages", json::array()}, {"state", "ready"}, {"last_run", nullptr}}) {}

void AgentSession::save_result(RunResult& result) {
    record(document_, result);
    if (result.resumable && !can_resume(document_)) {
        result.resumable = false;
        record(document_, result);
    }
    if (!store_) return;
    try { store_->save(document_); }
    catch (const std::exception& e) { persistence_failure(document_, result, e.what()); }
    catch (...) { persistence_failure(document_, result, "store threw a non-standard exception"); }
}

RunResult AgentSession::run(const std::string& prompt, const Callbacks& callbacks) {
    SessionOperation lock(this, mutex_);
    if (!lock.owns_lock()) return failure("session_busy", "session operation already in progress", RunStatus::blocked);
    if (document_.value("state", "") == "running")
        return failure("execution_interrupted", "restored running session has an unknown outcome; start a new session instead of replaying", RunStatus::blocked);
    try { if (store_ && !lease_) lease_ = store_->acquire(document_["id"].get<std::string>()); }
    catch (const std::exception& e) { return failure("session_lock", e.what()); }
    catch (...) { return failure("session_lock", "store acquire failed"); }
    RunResult result;
    const json before = document_["messages"];
    if (!begin_run(document_, store_, result)) return result;
    try { result = runtime_.run(document_["messages"], prompt, options_, callbacks); }
    catch (const std::exception& e) { result = failure("runtime", e.what()); }
    catch (...) { result = failure("runtime", "runtime threw a non-standard exception"); }
    check_history_or_rollback(document_, before, result);
    save_result(result);
    return result;
}

RunResult AgentSession::resume(const Callbacks& callbacks) {
    SessionOperation lock(this, mutex_);
    if (!lock.owns_lock()) return failure("session_busy", "session operation already in progress", RunStatus::blocked);
    if (document_.value("state", "") == "running")
        return failure("execution_interrupted", "restored running session has an unknown outcome; start a new session instead of replaying", RunStatus::blocked);
    try { if (store_ && !lease_) lease_ = store_->acquire(document_["id"].get<std::string>()); }
    catch (const std::exception& e) { return failure("session_lock", e.what()); }
    catch (...) { return failure("session_lock", "store acquire failed"); }
    if (!can_resume(document_)) return failure("session_not_resumable", "session is not a resumable checkpoint", RunStatus::blocked);
    RunResult result;
    const json before = document_["messages"];
    if (!begin_run(document_, store_, result)) return result;
    try { result = runtime_.resume(document_["messages"], options_, callbacks); }
    catch (const std::exception& e) { result = failure("runtime", e.what()); }
    catch (...) { result = failure("runtime", "runtime threw a non-standard exception"); }
    check_history_or_rollback(document_, before, result);
    save_result(result);
    return result;
}

bool AgentSession::compact(const Callbacks& callbacks) {
    SessionOperation lock(this, mutex_);
    if (!lock.owns_lock()) throw std::runtime_error("session operation already in progress");
    if (store_ && !lease_) lease_ = store_->acquire(document_["id"].get<std::string>());
    if (document_.value("state", "") == "running") throw std::runtime_error("cannot compact an interrupted execution checkpoint");
    // Compact a copy so even a throwing callback cannot partially commit.
    json updated = document_["messages"];
    if (!runtime_.compact(updated, options_, callbacks)) return false;
    validate_history(updated);
    document_["messages"] = std::move(updated);
    if (store_) {
        try { store_->save(document_); }
        catch (const std::exception& e) {
            RunResult result = failure("persistence", "compact persistence failed");
            persistence_failure(document_, result, e.what());
            throw std::runtime_error(result.error);
        } catch (...) {
            RunResult result = failure("persistence", "compact persistence failed");
            persistence_failure(document_, result, "store threw a non-standard exception");
            throw std::runtime_error(result.error);
        }
    }
    return true;
}

void AgentSession::reconcile(const std::string& tool_call_id, const ToolResult& confirmed) {
    SessionOperation lock(this, mutex_);
    if (!lock.owns_lock()) throw std::runtime_error("session operation already in progress");
    if (document_.value("state", "") == "running") throw std::runtime_error("cannot infer the unrecorded outcome of an interrupted execution");
    if (store_ && !lease_) lease_ = store_->acquire(document_["id"].get<std::string>());

    // Only the trusted host supplies the actual outcome. All edits and history
    // validation happen on a copy; this operation never executes tools/models.
    json updated = document_;
    reconcile_tool_result(updated["messages"], tool_call_id, confirmed);
    validate_history(updated["messages"]);
    RunResult result = failure("reconciled", "tool outcome confirmed by trusted host");
    result.resumable = true;
    record(updated, result);
    result.resumable = can_resume(updated);
    record(updated, result);
    const json audit = {{"tool_call_id", tool_call_id}, {"source", "trusted_host"},
                        {"previous_run", document_["last_run"]},
                        {"confirmed", {{"content", confirmed.content}, {"is_error", confirmed.is_error},
                                       {"exit_code", confirmed.exit_code}, {"truncated", confirmed.truncated},
                                       {"artifact_id", confirmed.artifact_id},
                                       {"execution_uncertain", confirmed.execution_uncertain}}}};
    if (!updated.contains("reconciliations")) updated["reconciliations"] = json::array();
    if (!updated["reconciliations"].is_array()) throw std::runtime_error("invalid reconciliation audit");
    updated["reconciliations"].push_back(audit);
    validate_document(updated, updated["id"].get<std::string>());
    if (store_) {
        try { store_->save(updated); }
        catch (const std::exception& e) {
            // Retain the old uncertain/blocked history until confirmation is
            // durable. Even a store that wrote before throwing cannot cause a
            // replay through this in-memory session.
            persistence_failure(document_, result, e.what());
            document_["last_run"]["reconciliation_attempt"] = audit;
            throw std::runtime_error(result.error);
        } catch (...) {
            persistence_failure(document_, result, "store threw a non-standard exception");
            document_["last_run"]["reconciliation_attempt"] = audit;
            throw std::runtime_error(result.error);
        }
    }
    document_.swap(updated);
}

void AgentSession::restore(const std::string& id) {
    SessionOperation lock(this, mutex_);
    if (!lock.owns_lock()) throw std::runtime_error("session operation already in progress");
    if (!store_) throw std::runtime_error("restore requires a session store");
    if (!valid_name(id)) throw std::runtime_error("invalid session id");
    const bool reuse = id == document_["id"].get<std::string>() && static_cast<bool>(lease_);
    std::unique_ptr<SessionLease> replacement;
    if (!reuse) replacement = store_->acquire(id);
    json loaded = store_->load(id);
    validate_document(loaded, id);
    fs::path cwd(loaded["cwd"].get<std::string>());
    // Both swaps are no-throw; validation and allocation happened while the old
    // document/lease were intact. The old lease is released only after commit.
    document_.swap(loaded);
    options_.cwd.swap(cwd);
    if (!reuse) lease_.swap(replacement);
}

json AgentSession::snapshot() const {
    SessionOperation lock(this, mutex_);
    if (!lock.owns_lock()) throw std::runtime_error("session operation already in progress");
    return document_;
}
} // namespace ai_base
