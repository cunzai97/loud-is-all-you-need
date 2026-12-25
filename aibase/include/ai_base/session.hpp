#pragma once
#include "runtime.hpp"
#include <mutex>
namespace ai_base {
// Optional high-level host. No implicit files/config/tools; custom store is injected.
// Concurrent/reentrant operations fail fast instead of mutating a running history.
class AgentSession {
public:
    AgentSession(Model&, const ToolRegistry&, RunOptions = {}, SessionStore* = nullptr);
    RunResult run(const std::string& prompt, const Callbacks& = {});
    RunResult resume(const Callbacks& = {});
    bool compact(const Callbacks& = {});
    void restore(const std::string& id);
    void reconcile(const std::string& tool_call_id, const ToolResult& confirmed);
    json snapshot() const;
private:
    Runtime runtime_;
    RunOptions options_;
    SessionStore* store_;
    json document_;
    std::unique_ptr<SessionLease> lease_;
    mutable std::mutex mutex_;
    void save_result(RunResult&);
};
} // namespace ai_base
