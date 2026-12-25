#pragma once
#include "json.hpp"
#include <filesystem>
#include <chrono>
#include <utility>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai_base {
using json = nlohmann::json;
namespace fs = std::filesystem;

// Callbacks are synchronous, except cancelled may also be polled by a transport
// watcher thread. Returning false from event requests cancellation.
struct Callbacks {
    std::function<bool(const json&)> event;
    std::function<bool()> cancelled;
    std::function<bool(const std::string&, const json&)> approve;
    std::function<std::string(const json&)> ask;
};
struct ModelRequest {
    json messages = json::array();
    json tools = json::array();
    int max_tokens = 4096;
    double temperature = 0.2;
    double top_p = 1.0; // 1.0 means "do not send" (server default applies)
};
struct ModelResponse {
    json message = {{"role", "assistant"}, {"content", ""}};
    json usage = json::object();
    std::string finish_reason;
};
enum class ModelErrorKind { unknown, transport, rate_limit, protocol, context_limit, authentication, tls, configuration, cancelled, filtered };
const char* error_kind_name(ModelErrorKind);
class ModelError : public std::runtime_error {
public:
    int status;
    bool retryable;
    ModelErrorKind kind;
    ModelError(std::string message, int status = 0, bool retryable = false, ModelErrorKind kind = ModelErrorKind::unknown)
        : std::runtime_error(std::move(message)), status(status), retryable(retryable), kind(kind) {}
};
class Model {
public:
    virtual ~Model() = default;
    // One model call; no agent, session, tools executed or implicit files loaded.
    virtual ModelResponse complete(const ModelRequest&, const Callbacks& = {}) = 0;
};
// Expected tool failure with an explicit execution outcome; unknown C++ exceptions
// after entering a side-effecting handler remain conservative/uncertain.
class ToolError : public std::runtime_error {
public:
    int exit_code;
    bool execution_uncertain;
    ToolError(std::string message, int code = 1, bool uncertain = false)
        : std::runtime_error(std::move(message)), exit_code(code), execution_uncertain(uncertain) {}
};
struct ToolContext {
    fs::path cwd;
    Callbacks callbacks;
    int timeout_seconds = 600;
    bool side_effects = true; // trusted descriptor propagated to supervised helpers
    std::function<void(const std::string&)> output;
    size_t max_output_bytes = 64 * 1024;
    size_t max_total_output_bytes = 64 * 1024; // Runtime raises this when an artifact store is configured.
    std::chrono::steady_clock::time_point deadline{};
    void check() const; // cooperative cancellation/deadline; never force-kills C++ threads
};
struct ToolResult {
    std::string content;
    bool is_error = false;
    int exit_code = 0;
    bool truncated = false;
    std::string artifact_id;
    bool execution_uncertain = false;
    ToolResult(std::string content = {}, bool is_error = false, int exit_code = 0,
               bool truncated = false, std::string artifact_id = {}, bool execution_uncertain = false)
        : content(std::move(content)), is_error(is_error), exit_code(exit_code), truncated(truncated),
          artifact_id(std::move(artifact_id)), execution_uncertain(execution_uncertain) {}
};
struct Tool {
    std::string name;
    std::string description;
    json parameters = {{"type", "object"}, {"properties", json::object()}, {"additionalProperties", false}};
    bool requires_approval = true;
    std::function<ToolResult(const json&, const ToolContext&)> execute;
    std::vector<std::string> aliases;
    std::function<void(const json&)> validate;
    bool side_effects = true; // explicitly declare trusted read-only/idempotent handlers false
};
class ToolRegistry {
public:
    void add(Tool tool);
    const Tool* find(const std::string& name) const;
    json definitions() const;
    std::vector<std::string> names() const;
private:
    std::map<std::string, Tool> tools_;
    std::map<std::string, std::string> aliases_;
};
// Supported schema subset is documented in docs/ARCHITECTURE.md.
void validate_arguments(const json& schema, const json& value);
bool valid_name(const std::string&);

class ArtifactStore {
public:
    virtual ~ArtifactStore() = default;
    virtual std::string save(const std::string& content) = 0;
    virtual std::string read(const std::string& id, size_t offset = 0, size_t limit = 64 * 1024) = 0;
};
struct RunOptions {
    std::string system_prompt = "You are a helpful assistant. Use evidence and report results truthfully.";
    fs::path cwd = fs::current_path();
    int max_steps = 32;
    int max_tokens = 4096;
    double temperature = 0.2;
    double top_p = 1.0; // 1.0 means "do not send" (server default applies)
    int context_window = 32768;
    int reserve_tokens = 4096;
    int retry_attempts = 3;
    int retry_delay_ms = 250;
    int tool_timeout_seconds = 600;
    bool auto_compact = true;
    int max_tool_calls = 128;
    int max_consecutive_tool_errors = 3;
    int no_progress_limit = 3; // 0 explicitly disables repeated identical call/result detection
    int max_compact_requests = 32;
    int keep_recent_tool_batches = 2;
    size_t tool_output_limit = 64 * 1024;
    size_t tool_output_total_limit = 8 * 1024 * 1024;
    ArtifactStore* artifact_store = nullptr; // opt-in trusted storage, no implicit filesystem IO
    std::string compact_prompt = "Summarize the conversation for continuation: goals, constraints, established facts, completed actions, unresolved questions and next steps. Do not invent results.";
};
// Raw Model::complete remains one request; ordinary applications use this common executor.
void validate_model_response(const ModelResponse&);
void validate_history(const json&);
bool resumable_history(const json&); // checkpoint shape only; durable running state must also be checked
// Trusted host confirms the actual outcome; never executes/retries the tool.
void reconcile_tool_result(json&, const std::string& tool_call_id, const ToolResult& confirmed);
ModelResponse complete_with_retry(Model&, const ModelRequest&, const RunOptions& = {}, const Callbacks& = {});
enum class RunStatus { completed, cancelled, step_limit, failed, partial, blocked };
const char* status_name(RunStatus);
struct RunResult {
    RunStatus status = RunStatus::failed;
    std::string answer;
    std::string error;
    int steps = 0;
    json usage = json::object();
    std::string error_code;
    std::string finish_reason;
    bool resumable = false;
    int tool_calls = 0;
};
class Runtime {
public:
    Runtime(Model& model, const ToolRegistry& tools) : model_(model), tools_(tools) {}
    RunResult run(json& messages, const std::string& prompt, const RunOptions& = {}, const Callbacks& = {});
    RunResult resume(json& messages, const RunOptions& = {}, const Callbacks& = {});
    bool compact(json& messages, const RunOptions&, const Callbacks& = {});
private:
    RunResult run_impl(json&, const std::string* prompt, const RunOptions&, const Callbacks&);
    Model& model_;
    const ToolRegistry& tools_;
};
int64_t estimate_tokens(const json& messages);
std::string make_id();

// Storage is an adapter, not a runtime requirement. Session documents contain
// id, cwd, messages; applications may add other JSON fields.
class SessionLease { public: virtual ~SessionLease() = default; };
class SessionStore {
public:
    virtual ~SessionStore() = default;
    virtual json load(const std::string& id) = 0;
    virtual void save(const json& session) = 0;
    virtual std::unique_ptr<SessionLease> acquire(const std::string&) { return {}; } // custom stores define cross-host coordination
};
} // namespace ai_base
