#include "ai_base/runtime.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <limits>
#include <set>
#include <thread>

namespace ai_base {
namespace {
constexpr size_t text_limit = 64 * 1024;
std::string safe_text(std::string text, size_t limit = text_limit) {
    text = json::parse(json(text).dump(-1, ' ', false, json::error_handler_t::replace)).get<std::string>();
    if (text.size() > limit) {
        const std::string notice = "\n[output truncated]\n";
        size_t end = limit > notice.size() ? limit - notice.size() : limit;
        while (end && (static_cast<unsigned char>(text[end]) & 0xc0) == 0x80) --end;
        text.resize(end);
        if (limit > notice.size()) text += notice;
    }
    return text;
}
bool has_type(const std::string& type, const json& value) {
    if (type == "object") return value.is_object();
    if (type == "array") return value.is_array();
    if (type == "string") return value.is_string();
    if (type == "integer") return value.is_number_integer() || value.is_number_unsigned();
    if (type == "number") return value.is_number() && std::isfinite(value.get<double>());
    if (type == "boolean") return value.is_boolean();
    if (type == "null") return value.is_null();
    throw std::runtime_error("unsupported schema type: " + type);
}
void check_schema(const json& schema, unsigned depth = 0) {
    if (!schema.is_object() || depth > 32) throw std::runtime_error("invalid or excessively nested tool schema");
    static const std::set<std::string> keywords = {"type", "properties", "required", "additionalProperties", "items",
        "enum", "const", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
        "minItems", "maxItems", "description", "title", "default", "$schema"};
    for (auto it = schema.begin(); it != schema.end(); ++it)
        if (!keywords.count(it.key())) throw std::runtime_error("unsupported tool schema keyword: " + it.key());
    if (schema.contains("type")) {
        const json& types = schema["type"];
        if (!types.is_string() && !types.is_array()) throw std::runtime_error("schema type must be string or array");
        for (const auto& type : types.is_array() ? types : json::array({types})) {
            if (!type.is_string()) throw std::runtime_error("schema type entries must be strings");
            (void)has_type(type.get<std::string>(), nullptr);
        }
    }
    if (schema.contains("properties")) {
        if (!schema["properties"].is_object()) throw std::runtime_error("schema properties must be object");
        for (const auto& property : schema["properties"]) check_schema(property, depth + 1);
    }
    if (schema.contains("required")) {
        if (!schema["required"].is_array()) throw std::runtime_error("schema required must be array");
        for (const auto& name : schema["required"]) if (!name.is_string()) throw std::runtime_error("required names must be strings");
    }
    if (schema.contains("additionalProperties") && !schema["additionalProperties"].is_boolean())
        throw std::runtime_error("additionalProperties must be boolean in this schema subset");
    if (schema.contains("items")) check_schema(schema["items"], depth + 1);
    if (schema.contains("enum") && (!schema["enum"].is_array() || schema["enum"].empty())) throw std::runtime_error("enum must be nonempty array");
    for (const auto* key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})
        if (schema.contains(key) && (!schema[key].is_number() || !std::isfinite(schema[key].get<double>()))) throw std::runtime_error("invalid numeric schema bound");
    for (const auto* key : {"minLength", "maxLength", "minItems", "maxItems"})
        if (schema.contains(key) && (!schema[key].is_number_integer() || schema[key].get<int64_t>() < 0)) throw std::runtime_error("invalid length schema bound");
}
void validate(const json& schema, const json& value, const std::string& path, unsigned depth) {
    if (depth > 32) throw std::runtime_error("arguments nested too deeply");
    const auto reject = [&](const std::string& why) { throw std::runtime_error(path + ": " + why); };
    if (schema.contains("type")) {
        const json& types = schema["type"];
        bool match = false;
        for (const auto& type : types.is_array() ? types : json::array({types})) match |= has_type(type.get<std::string>(), value);
        if (!match) reject("unexpected JSON type");
    }
    if (schema.contains("enum") && std::find(schema["enum"].begin(), schema["enum"].end(), value) == schema["enum"].end()) reject("value not in enum");
    if (schema.contains("const") && schema["const"] != value) reject("value differs from const");
    if (value.is_object()) {
        for (const auto& name : schema.value("required", json::array())) if (!value.contains(name.get<std::string>())) reject("missing required field " + name.get<std::string>());
        const json properties = schema.value("properties", json::object());
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (properties.contains(it.key())) validate(properties[it.key()], it.value(), path + "." + it.key(), depth + 1);
            else if (!schema.value("additionalProperties", true)) reject("unexpected field " + it.key());
        }
    }
    if (value.is_number()) {
        const double n = value.get<double>();
        if (!std::isfinite(n)) reject("non-finite number");
        if (schema.contains("minimum") && n < schema["minimum"].get<double>()) reject("below minimum");
        if (schema.contains("maximum") && n > schema["maximum"].get<double>()) reject("above maximum");
        if (schema.contains("exclusiveMinimum") && n <= schema["exclusiveMinimum"].get<double>()) reject("below exclusive minimum");
        if (schema.contains("exclusiveMaximum") && n >= schema["exclusiveMaximum"].get<double>()) reject("above exclusive maximum");
    }
    if (value.is_string()) {
        const std::string& text = value.get_ref<const std::string&>();
        size_t length = 0;
        for (unsigned char ch : text) if ((ch & 0xc0) != 0x80) ++length;
        if (schema.contains("minLength") && length < schema["minLength"].get<size_t>()) reject("string too short");
        if (schema.contains("maxLength") && length > schema["maxLength"].get<size_t>()) reject("string too long");
    }
    if (value.is_array()) {
        if (schema.contains("minItems") && value.size() < schema["minItems"].get<size_t>()) reject("array too short");
        if (schema.contains("maxItems") && value.size() > schema["maxItems"].get<size_t>()) reject("array too long");
        if (schema.contains("items")) for (size_t i = 0; i < value.size(); ++i) validate(schema["items"], value[i], path + "[" + std::to_string(i) + "]", depth + 1);
    }
}
void options_valid(const RunOptions& o) {
    if (o.max_steps < 1 || o.max_steps > 10000 || o.max_tokens < 1 || o.context_window < 128 ||
        o.reserve_tokens < o.max_tokens || o.reserve_tokens >= o.context_window || o.retry_attempts < 1 || o.retry_attempts > 10 ||
        o.retry_delay_ms < 0 || o.retry_delay_ms > 60000 || o.tool_timeout_seconds < 1 || o.tool_timeout_seconds > 86400 ||
        o.max_tool_calls < 1 || o.max_consecutive_tool_errors < 0 || o.no_progress_limit < 0 ||
        o.max_compact_requests < 1 || o.keep_recent_tool_batches < 0 || !o.tool_output_limit ||
        o.tool_output_total_limit < o.tool_output_limit ||
        !std::isfinite(o.temperature) || o.temperature < 0 || o.temperature > 2 ||
        !std::isfinite(o.top_p) || o.top_p <= 0 || o.top_p > 1)
        throw std::runtime_error("invalid runtime options");
}
void add_usage(json& total, const json& usage) {
    if (!usage.is_object()) { total["accounting_incomplete"] = true; return; }
    if (usage.value("accounting_incomplete", json(false)) == true) total["accounting_incomplete"] = true;
    for (const auto* key : {"prompt_tokens", "completion_tokens", "total_tokens"}) {
        if (!usage.contains(key)) continue;
        const auto& value = usage[key];
        if (!value.is_number_integer() ||
            (value.is_number_unsigned() && value.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))) {
            total["accounting_incomplete"] = true; continue;
        }
        const int64_t amount = value.get<int64_t>();
        if (amount < 0) { total["accounting_incomplete"] = true; continue; }
        const int64_t before = total.value(key, int64_t{0});
        if (amount > std::numeric_limits<int64_t>::max() - before) {
            total[key] = std::numeric_limits<int64_t>::max(); total["accounting_overflow"] = true;
        } else total[key] = before + amount;
    }
}

}
bool valid_name(const std::string& name) {
    return !name.empty() && name.size() <= 64 && std::all_of(name.begin(), name.end(), [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
    });
}
void validate_arguments(const json& schema, const json& value) { check_schema(schema); validate(schema, value, "$", 0); }
void ToolRegistry::add(Tool tool) {
    if (!valid_name(tool.name) || !tool.execute || tool.description.empty()) throw std::runtime_error("invalid tool registration");
    check_schema(tool.parameters);
    if (tool.parameters.value("type", json(nullptr)) != "object") throw std::runtime_error("tool parameter schema must have object type");
    std::set<std::string> pending{tool.name};
    for (const auto& alias : tool.aliases) if (!valid_name(alias) || !pending.insert(alias).second) throw std::runtime_error("invalid or duplicate tool alias");
    for (const auto& name : pending) if (tools_.count(name) || aliases_.count(name)) throw std::runtime_error("tool name collision: " + name);
    const std::string name = tool.name;
    for (const auto& alias : tool.aliases) aliases_[alias] = name;
    tools_.emplace(name, std::move(tool));
}
const Tool* ToolRegistry::find(const std::string& name) const {
    auto alias = aliases_.find(name);
    auto found = tools_.find(alias == aliases_.end() ? name : alias->second);
    return found == tools_.end() ? nullptr : &found->second;
}
json ToolRegistry::definitions() const {
    json out = json::array();
    for (const auto& pair : tools_) out.push_back({{"type", "function"}, {"function", {{"name", pair.first}, {"description", pair.second.description}, {"parameters", pair.second.parameters}}}});
    return out;
}
std::vector<std::string> ToolRegistry::names() const {
    std::vector<std::string> out;
    for (const auto& pair : tools_) out.push_back(pair.first);
    return out;
}
std::string make_id() {
    static std::atomic<uint64_t> count{0};
    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    std::random_device random;
    return std::to_string(now) + "-" + std::to_string(random()) + "-" + std::to_string(count++);
}
int64_t estimate_tokens(const json& messages) {
    // Byte heuristic, not a tokenizer or provider usage report.
    return static_cast<int64_t>(messages.dump().size() / 3 + (messages.is_array() ? messages.size() * 12 : 12));
}
const char* status_name(RunStatus status) {
    switch (status) {
        case RunStatus::completed: return "completed";
        case RunStatus::cancelled: return "cancelled";
        case RunStatus::step_limit: return "step_limit";
        case RunStatus::partial: return "partial";
        case RunStatus::blocked: return "blocked";
        default: return "failed";
    }
}
const char* error_kind_name(ModelErrorKind kind) {
    switch (kind) {
        case ModelErrorKind::transport: return "transport";
        case ModelErrorKind::rate_limit: return "rate_limit";
        case ModelErrorKind::protocol: return "protocol";
        case ModelErrorKind::context_limit: return "context_limit";
        case ModelErrorKind::authentication: return "authentication";
        case ModelErrorKind::tls: return "tls";
        case ModelErrorKind::configuration: return "configuration";
        case ModelErrorKind::cancelled: return "cancelled";
        case ModelErrorKind::filtered: return "filtered";
        default: return "unknown";
    }
}
void ToolContext::check() const {
    if (callbacks.cancelled && callbacks.cancelled())
        throw ModelError("tool execution cancelled", 0, false, ModelErrorKind::cancelled);
    if (deadline != std::chrono::steady_clock::time_point{} && std::chrono::steady_clock::now() >= deadline)
        throw std::runtime_error("tool cooperative deadline exceeded");
}
namespace {
[[noreturn]] void protocol(const std::string& why) {
    throw ModelError(why, 0, true, ModelErrorKind::protocol);
}
json calls_of(const json& message) { return message.value("tool_calls", json::array()); }
void check_assistant(const json& m, bool require_output) {
    if (!m.is_object() || m.value("role", "") != "assistant") protocol("model message must be assistant");
    if (m.contains("content") && !m["content"].is_null() && !m["content"].is_string()) protocol("assistant content must be text or null");
    const auto calls = calls_of(m);
    if (!calls.is_array() || calls.size() > 128) protocol("invalid or excessive tool calls");
    std::set<std::string> ids;
    for (const auto& c : calls) {
        if (!c.is_object() || !c.contains("id") || !c["id"].is_string() || c["id"].get<std::string>().empty() ||
            !ids.insert(c["id"].get<std::string>()).second) protocol("tool IDs must be unique nonempty strings");
        if (c.value("type", "function") != "function" || !c.contains("function") || !c["function"].is_object()) protocol("invalid tool function");
        const auto& f = c["function"];
        if (!f.contains("name") || !f["name"].is_string() || !valid_name(f["name"].get<std::string>()) ||
            !f.contains("arguments") || (!f["arguments"].is_string() && !f["arguments"].is_object())) protocol("invalid tool name or argument type");
    }
    if (require_output && calls.empty() && (!m.contains("content") || !m["content"].is_string() || m["content"].get<std::string>().empty()))
        protocol("model returned no final content or tools");
}
// Metadata is local checkpoint state, never sent as provider protocol extensions.
json wire_history(json messages) {
    for (auto& m : messages) {
        if (m.value("_runtime", json::object()).value("finish_reason", "") == "content_filter" &&
            m.value("content", json(nullptr)).is_null()) m["content"] = "";
        if (m.value("_runtime", json::object()).value("finish_reason", "") == "content_filter" &&
            m.value("content", json(nullptr)) == "") m["content"] = "[Content-filtered response: no content returned.]";
        if (m.value("_runtime", json::object()).value("finish_reason", "") == "length" &&
            (m.value("content", json(nullptr)).is_null() || m.value("content", json(nullptr)) == ""))
            m["content"] = "[The previous generation exhausted its output budget before returning a final answer. Continue and provide the answer.]";
        m.erase("_runtime");
    }
    return messages;
}
bool uncertain_history(const json& messages) {
    if (!messages.is_array()) return false;
    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        if (m.contains("_runtime") && m["_runtime"].is_object() && m["_runtime"].value("execution_uncertain", json(false)) == true) return true;

    }
    return false;
}
bool blocked_history(const json& messages) {
    if (!messages.is_array()) return false;
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        const auto& m = *it;
        if (!m.is_object()) continue;
        const auto meta = m.value("_runtime", json::object());
        if (meta.is_object() && meta.value("blocked", json(false)) == true) return true;
        if (m.value("role", json(nullptr)) == "user" &&
            (!meta.is_object() || meta.value("continuation", json(false)) != true)) break;
    }
    return false;
}
bool checkpoint_resumable(const json& messages) {
    if (!messages.is_array() || messages.empty() || uncertain_history(messages) || blocked_history(messages)) return false;
    const auto& last = messages.back();
    if (!last.is_object()) return false;
    const auto role = last.value("role", json(nullptr));
    if (role == "user" || role == "tool") return true;
    if (role != "assistant" || !calls_of(last).empty()) return false;
    return last.value("_runtime", json::object()).value("finish_reason", json(nullptr)) == "length";
}
std::string result_content(const ToolResult& r) {
    if (!r.content.empty() && !r.is_error && r.exit_code == 0 && !r.truncated && r.artifact_id.empty() && !r.execution_uncertain) return r.content;
    return json{{"is_error", r.is_error || r.exit_code != 0}, {"exit_code", r.exit_code}, {"content", r.content},
                {"truncated", r.truncated}, {"artifact_id", r.artifact_id}, {"execution_uncertain", r.execution_uncertain}}.dump();
}
bool retry_allowed(const ModelError& e) {
    if (e.status == 401 || e.status == 403) return false;
    switch (e.kind) {
        case ModelErrorKind::authentication: case ModelErrorKind::tls: case ModelErrorKind::configuration:
        case ModelErrorKind::cancelled: case ModelErrorKind::filtered: case ModelErrorKind::context_limit: return false;
        default: return e.retryable || e.kind == ModelErrorKind::protocol;
    }
}
}
void validate_model_response(const ModelResponse& response) {
    try {
        // Filtering is a terminal refusal even when the provider redacts all content.
        check_assistant(response.message, response.finish_reason != "content_filter" && response.finish_reason != "length");
        const auto& f = response.finish_reason;
        if (f != "stop" && f != "tool_calls" && f != "length" && f != "content_filter") protocol("missing or unsupported finish_reason");
        if (f == "tool_calls" && calls_of(response.message).empty()) protocol("tool_calls finish without tools");
        // Some OpenAI-compatible servers use stop for a complete native tool batch.
        // It is still terminal; schema validation and truncated/filtered refusal remain mandatory.
        if (!response.usage.is_object()) protocol("usage must be an object");
        (void)response.message.dump(); // invalid UTF-8 is a protocol error, not silently rewritten
    } catch (const ModelError& e) {
        if (response.finish_reason == "content_filter") throw ModelError(e.what(), e.status, false, ModelErrorKind::filtered);
        throw;
    } catch (const json::exception& e) {
        if (response.finish_reason == "content_filter") throw ModelError(std::string("invalid filtered model JSON: ") + e.what(), 0, false, ModelErrorKind::filtered);
        protocol(std::string("invalid model JSON: ") + e.what());
    }
}
void validate_history(const json& messages) {
    try {
        if (!messages.is_array()) protocol("history must be an array");
        std::set<std::string> pending;
        for (const auto& m : messages) {
            if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) protocol("invalid history message");
            if (m.contains("_runtime")) {
                const auto& meta = m["_runtime"];
                if (!meta.is_object()) protocol("invalid checkpoint metadata");
                for (const auto* key : {"blocked", "continuation", "execution_uncertain"})
                    if (meta.contains(key) && !meta[key].is_boolean()) protocol("invalid checkpoint flag");
                for (const auto* key : {"finish_reason", "continuation_prefix"})
                    if (meta.contains(key) && !meta[key].is_string()) protocol("invalid checkpoint text");
            }
            const auto role = m["role"].get<std::string>();
            if (role == "tool") {
                if (!m.contains("tool_call_id") || !m["tool_call_id"].is_string() || !pending.erase(m["tool_call_id"].get<std::string>())) protocol("unpaired tool result");
                if (!m.contains("content") || !m["content"].is_string()) protocol("tool result must be text");
            } else {
                if (!pending.empty()) protocol("unclosed assistant tool batch");
                if (role == "assistant") {
                    const auto finish = m.value("_runtime", json::object()).value("finish_reason", "");
                    check_assistant(m, finish != "content_filter" && finish != "length");
                    for (const auto& c : calls_of(m)) pending.insert(c["id"].get<std::string>());
                } else if (role == "system" || role == "user") {
                    if (!m.contains("content") || !m["content"].is_string()) protocol("history content must be text");
                } else protocol("unsupported history role");
            }
        }
        if (!pending.empty()) protocol("history ends in open tool batch");
        (void)messages.dump();
    } catch (const json::exception& e) { protocol(std::string("invalid history JSON: ") + e.what()); }
}
bool resumable_history(const json& messages) {
    try { validate_history(messages); return checkpoint_resumable(messages); } catch (...) { return false; }
}
void reconcile_tool_result(json& messages, const std::string& tool_call_id, const ToolResult& confirmed) {
    // Only a trusted host may call this API after observing the actual outcome.
    // Validate both ends of a copy transaction; never execute or discard other results.
    validate_history(messages);
    if (tool_call_id.empty() || confirmed.execution_uncertain || confirmed.content.size() > text_limit)
        throw std::runtime_error("invalid tool-result confirmation");
    const bool failed = confirmed.is_error || confirmed.exit_code != 0;
    json envelope = {{"host_confirmed", true}, {"status", failed ? "failure" : "success"},
        {"confirmation", "Trusted host manually confirmed the actual outcome. This action is completed; do not replay it."},
        {"is_error", failed}, {"exit_code", confirmed.exit_code}, {"content", confirmed.content},
        {"truncated", confirmed.truncated}, {"artifact_id", confirmed.artifact_id}, {"execution_uncertain", false}};
    const std::string content = envelope.dump(); // reject invalid UTF-8, never truncate a confirmation
    size_t matches = 0, owner = messages.size(), target = messages.size(), batch_owner = messages.size();
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m["role"] == "assistant") {
            batch_owner = i;
            for (const auto& c : calls_of(m)) {
                if (c["id"] == tool_call_id) { ++matches; owner = i; }
            }
        } else if (m["role"] == "tool" && m["tool_call_id"] == tool_call_id) {
            target = i;
            if (owner != batch_owner) throw std::runtime_error("ambiguous tool-result confirmation");
        }
    }
    // IDs need only be unique within a provider batch. Reused IDs across batches
    // cannot be safely addressed by this host API's single ID, even if one is resolved.
    if (matches != 1 || target == messages.size()) throw std::runtime_error("unknown or ambiguous tool call ID");
    if (!uncertain_history(json::array({messages[target]}))) throw std::runtime_error("tool result is not execution-uncertain");
    json updated = messages;
    auto& result = updated[target];
    result["_runtime"]["reconciliation"] = {{"original_result", messages[target]}, {"confirmed_by", "trusted_host"}};
    result["_runtime"].erase("execution_uncertain");
    result["content"] = content; // replace the old uncertain body, retaining it in local audit only
    bool unresolved_batch = false;
    for (size_t i = owner + 1; i < updated.size() && updated[i]["role"] == "tool"; ++i)
        unresolved_batch |= uncertain_history(json::array({updated[i]}));
    if (!unresolved_batch && (updated[owner].value("_runtime", json::object()).value("finish_reason", "tool_calls") == "tool_calls" ||
         updated[owner].value("_runtime", json::object()).value("finish_reason", "tool_calls") == "stop") &&
        updated[owner].contains("_runtime")) updated[owner]["_runtime"].erase("blocked");
    validate_history(updated);
    messages = std::move(updated);
}
ModelResponse complete_with_retry(Model& model, const ModelRequest& request, const RunOptions& options, const Callbacks& callbacks) {
    options_valid(options);
    validate_history(request.messages);
    for (int attempt = 0;; ++attempt) {
        std::atomic_bool observed_output{false}, stopped{false};
        Callbacks cb = callbacks;
        cb.cancelled = [&] {
            if (stopped.load()) return true;
            try { return callbacks.cancelled && callbacks.cancelled(); }
            catch (...) { stopped.store(true); return true; }
        };
        cb.event = [&](const json& e) {
            const auto type = e.value("type", json(""));
            if (type == "content_delta" || type == "thinking_delta" || type == "tool_call_delta") observed_output = true;
            try { if (callbacks.event && !callbacks.event(e)) stopped = true; }
            catch (...) { stopped = true; throw ModelError("model event callback failed", 0, false, ModelErrorKind::cancelled); }
            return !stopped;
        };
        try {
            if (cb.cancelled()) throw ModelError("cancelled", 0, false, ModelErrorKind::cancelled);
            ModelResponse response;
            try { response = model.complete(request, cb); }
            catch (const json::exception& e) { protocol(std::string("model JSON error: ") + e.what()); }
            catch (const ModelError&) { throw; }
            catch (const std::exception& e) { throw ModelError(e.what()); }
            catch (...) { throw ModelError("model callback failed"); }
            if (cb.cancelled()) throw ModelError("cancelled", 0, false, ModelErrorKind::cancelled);
            if (!response.usage.is_object()) response.usage = {{"accounting_incomplete", true}};
            validate_model_response(response);
            return response;
        } catch (const ModelError& e) {
            if (!retry_allowed(e) || observed_output || attempt + 1 >= options.retry_attempts || cb.cancelled()) throw;
            const int delay = std::min(60000, options.retry_delay_ms * (1 << std::min(attempt, 7)));
            if (callbacks.event && !callbacks.event({{"type", "retry"}, {"attempt", attempt + 2}, {"delay_ms", delay}, {"status", e.status}, {"error_code", error_kind_name(e.kind)}}))
                throw ModelError("retry cancelled", 0, false, ModelErrorKind::cancelled);
            const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay);
            while (std::chrono::steady_clock::now() < until) {
                if (cb.cancelled()) throw ModelError("cancelled", 0, false, ModelErrorKind::cancelled);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
    }
}
RunResult Runtime::run(json& messages, const std::string& prompt, const RunOptions& options, const Callbacks& callbacks) {
    return run_impl(messages, &prompt, options, callbacks);
}
RunResult Runtime::resume(json& messages, const RunOptions& options, const Callbacks& callbacks) {
    return run_impl(messages, nullptr, options, callbacks);
}
RunResult Runtime::run_impl(json& messages, const std::string* prompt, const RunOptions& options, const Callbacks& callbacks) {
    RunResult result;
    auto stopped = std::make_shared<std::atomic_bool>(false);
    std::string callback_error;
    int compact_requests_used = 0;
    Callbacks cb = callbacks;
    cb.cancelled = [stopped, external = callbacks.cancelled]() {
        if (stopped->load()) return true;
        try { return external && external(); } catch (...) { stopped->store(true); return true; }
    };
    cb.event = [stopped, &callback_error, &compact_requests_used, external = callbacks.event](const json& event) {
        if (stopped->load()) return false;
        if (event.value("type", json("")) == "compact_request") ++compact_requests_used;
        try { if (external && !external(event)) stopped->store(true); }
        catch (const std::exception& e) { callback_error = std::string("event callback failed: ") + e.what(); stopped->store(true); }
        catch (...) { callback_error = "event callback failed"; stopped->store(true); }
        return !stopped->load();
    };
    if (callbacks.approve) cb.approve = [stopped, &callback_error, external = callbacks.approve](const std::string& name, const json& args) {
        try { return external(name, args); } catch (...) { callback_error = "approval callback failed"; stopped->store(true); throw; }
    };
    if (callbacks.ask) cb.ask = [stopped, &callback_error, external = callbacks.ask](const json& questions) {
        try { return external(questions); } catch (...) { callback_error = "ask callback failed"; stopped->store(true); throw; }
    };
    const auto emit = [&](json event) { return cb.event(event); };
    bool context_recovered = false;
    bool history_closed = false;
    int consecutive_errors = 0;
    std::string last_result_key;
    int repeated_results = 0;
    std::string continuation;
    bool append_continuation = false;
    auto block = [&](const std::string& code, const std::string& error) {
        result.status = RunStatus::blocked; result.error_code = code; result.error = error; result.resumable = false;
    };
    auto compact_once = [&] {
        if (compact_requests_used >= options.max_compact_requests)
            throw ModelError("run compaction request budget exhausted", 0, false, ModelErrorKind::context_limit);
        RunOptions bounded = options;
        bounded.max_compact_requests -= compact_requests_used;
        return compact(messages, bounded, cb);
    };
    try {
        options_valid(options); validate_history(messages); history_closed = true;
        if (prompt && (prompt->empty() || prompt->size() > 2 * 1024 * 1024)) throw std::runtime_error("invalid prompt");
        if (uncertain_history(messages)) {
            block("execution_uncertain", "history contains an uncertain tool execution; reconcile it explicitly before continuing");
        } else {
            if (!prompt) {
                if (messages.empty() || messages.back().value("role", "") == "system") throw std::runtime_error("no pending run to resume");
                const auto& last = messages.back();
                if (last.value("role", "") == "assistant" && calls_of(last).empty()) {
                    const auto reason = last.value("_runtime", json::object()).value("finish_reason", "stop");
                    if (reason != "length") { block("not_resumable", "completed or blocked response cannot be resumed"); }
                    else append_continuation = true;
                }
                // Recover the prefix also when an earlier continuation failed at a user/tool
                // checkpoint. The internal marker retains the exact prefix across compaction.
                for (size_t i = messages.size(); i > 0; --i) {
                    const auto& m = messages[i - 1];
                    const auto meta = m.value("_runtime", json::object());
                    if (m.value("role", "") == "user") {
                        if (!meta.value("continuation", false)) break;
                        if (meta.contains("continuation_prefix")) { continuation = meta["continuation_prefix"].get<std::string>() + continuation; break; }
                    }
                    if (m.value("role", "") == "assistant" && calls_of(m).empty()) continuation = m.value("content", "") + continuation;
                }
                if (blocked_history(messages)) block("not_resumable", "blocked checkpoint requires explicit intervention");
            }
            if (result.status != RunStatus::blocked) {
                if (messages.empty() || messages.front().value("role", "") != "system") messages.insert(messages.begin(), json{{"role", "system"}, {"content", options.system_prompt}});
                else messages.front()["content"] = options.system_prompt;
                emit({{"type", "run_start"}, {"resumed", !prompt}});
                if (prompt) {
                    messages.push_back({{"role", "user"}, {"content", *prompt}});
                    emit({{"type", "user_message"}, {"content", *prompt}});
                } else if (append_continuation) {
                    messages.push_back({{"role", "user"}, {"content", "Continue the incomplete assistant answer from exactly where it ended. Return only the new continuation, without repeating prior text."}, {"_runtime", {{"continuation", true}, {"continuation_prefix", continuation}}}});
                }
                const json definitions = tools_.definitions();
                const int64_t tool_tokens = definitions.empty() ? 0 : estimate_tokens(definitions);
                for (int step = 0; step < options.max_steps; ++step) {
                    if (cb.cancelled()) { result.status = RunStatus::cancelled; result.error_code = "cancelled"; break; }
                    if (estimate_tokens(wire_history(messages)) + tool_tokens > options.context_window - options.reserve_tokens) {
                        if (!options.auto_compact || !compact_once())
                            throw ModelError("estimated context budget exceeded; original history retained", 0, false, ModelErrorKind::context_limit);
                    }
                    ModelRequest request;
                    request.messages = wire_history(messages); request.tools = definitions;
                    request.max_tokens = options.max_tokens; request.temperature = options.temperature;
                    request.top_p = options.top_p;
                    ModelResponse response;
                    std::atomic_bool observed_output{false};
                    Callbacks model_cb = cb;
                    model_cb.event = [&](const json& e) {
                        const auto type = e.value("type", json(""));
                        if (type == "content_delta" || type == "thinking_delta" || type == "tool_call_delta") observed_output.store(true);
                        return cb.event(e);
                    };
                    try { response = complete_with_retry(model_, request, options, model_cb); }
                    catch (const ModelError& e) {
                        if (e.kind != ModelErrorKind::context_limit || context_recovered || observed_output.load() || !options.auto_compact || cb.cancelled()) throw;
                        context_recovered = true;
                        if (!compact_once()) throw;
                        request.messages = wire_history(messages);
                        response = complete_with_retry(model_, request, options, model_cb);
                    }
                    ++result.steps; add_usage(result.usage, response.usage);
                    result.finish_reason = response.finish_reason;
                    json message = response.message;
                    if (!message.contains("content") || message["content"].is_null()) message["content"] = "";
                    const json calls = calls_of(message);
                    message["_runtime"] = {{"finish_reason", response.finish_reason}};
                    if (response.finish_reason == "content_filter") message["_runtime"]["blocked"] = true;
                    messages.push_back(message);
                    const size_t assistant_index = messages.size() - 1;
                    emit({{"type", "assistant_message"}, {"message", wire_history(json::array({message}))[0]}, {"usage", response.usage}, {"finish_reason", response.finish_reason}});
                    if (calls.empty()) {
                        result.answer = continuation + message["content"].get<std::string>();
                        if (response.finish_reason == "content_filter") block("filtered", "model response was content-filtered");
                        else { result.status = response.finish_reason == "length" ? RunStatus::partial : RunStatus::completed; result.resumable = result.status == RunStatus::partial;
                            if (result.status == RunStatus::partial) result.error_code = "output_limit"; }
                        if (cb.cancelled()) result.status = RunStatus::cancelled;
                        break;
                    }
                    const bool refused = response.finish_reason == "length" || response.finish_reason == "content_filter";
                    if (refused) block(response.finish_reason == "length" ? "incomplete_tool_call" : "filtered", "truncated or filtered tool batch was not executed");
                    for (const auto& call : calls) {
                        const std::string id = call["id"].get<std::string>();
                        const std::string name = call["function"]["name"].get<std::string>();
                        json args = json::object();
                        ToolResult output;
                        const Tool* tool = tools_.find(name);
                        bool entered = false;
                        try {
                            if (cb.cancelled()) throw std::runtime_error("cancelled before tool execution");
                            if (result.status == RunStatus::blocked) throw std::runtime_error("tool not executed: " + result.error_code);
                            if (result.tool_calls >= options.max_tool_calls) {
                                block("tool_call_limit", "run tool-call budget exhausted"); throw std::runtime_error(result.error);
                            }
                            ++result.tool_calls; // processed calls, including validation/approval errors; cancelled slots are not calls
                            const auto& raw = call["function"]["arguments"];
                            args = raw.is_string() ? json::parse(raw.get<std::string>()) : raw;
                            if (!tool) throw std::runtime_error("tool is not registered: " + name);
                            validate_arguments(tool->parameters, args);
                            if (tool->validate) tool->validate(args);
                            if (!emit({{"type", "tool_start"}, {"id", id}, {"name", name}, {"arguments", args}}) || cb.cancelled()) throw std::runtime_error("cancelled before tool execution");
                            if (tool->requires_approval && (!cb.approve || !cb.approve(tool->name, args))) throw std::runtime_error("tool execution denied by approval policy");
                            if (cb.cancelled()) throw std::runtime_error("cancelled before tool execution");
                            ToolContext context;
                            context.cwd = options.cwd; context.callbacks = cb; context.timeout_seconds = options.tool_timeout_seconds; context.side_effects = tool->side_effects;
                            context.max_output_bytes = options.tool_output_limit;
                            context.max_total_output_bytes = options.artifact_store ? options.tool_output_total_limit : options.tool_output_limit;
                            context.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(options.tool_timeout_seconds);
                            size_t streamed = 0;
                            context.output = [&](const std::string& text) {
                                context.check();
                                if (streamed >= options.tool_output_limit) return;
                                auto delta = safe_text(text, options.tool_output_limit - streamed);
                                streamed += delta.size();
                                if (!emit({{"type", "tool_update"}, {"id", id}, {"name", name}, {"content_delta", delta}})) throw std::runtime_error("tool output consumer cancelled execution");
                            };
                            context.check(); entered = true;
                            output = tool->execute(args, context);
                            if (std::chrono::steady_clock::now() >= context.deadline) {
                                // The handler really returned this result; preserve it, but mark the deadline breach.
                                output.is_error = true; if (!output.exit_code) output.exit_code = 124;
                                emit({{"type", "tool_deadline"}, {"id", id}, {"returned", true}, {"hard_timeout", false}});
                                block("tool_timeout", "native handler returned after its cooperative deadline; its actual result was preserved");
                            }
                        } catch (const ToolError& e) {
                            output = {std::string("Error: ") + e.what(), true, e.exit_code, false, "", e.execution_uncertain};
                        } catch (const std::exception& e) {
                            output = {std::string("Error: ") + e.what(), true, 1, false, "", false};
                            output.execution_uncertain = entered && tool && tool->side_effects;
                        } catch (...) {
                            output = {"Error: tool callback failed", true, 1, false, "", false};
                            output.execution_uncertain = entered && tool && tool->side_effects;
                        }
                        if (output.exit_code != 0) output.is_error = true;
                        if (output.execution_uncertain) block("execution_uncertain", "tool execution failed after entry; side effects require reconciliation");
                        // Compare semantic results, not a store's potentially fresh artifact ID.
                        const size_t comparison_limit = options.artifact_store ? options.tool_output_total_limit : options.tool_output_limit;
                        const std::string progress_result = json{{"content", safe_text(output.content, comparison_limit)},
                            {"is_error", output.is_error}, {"exit_code", output.exit_code}, {"execution_uncertain", output.execution_uncertain}}.dump();
                        // Storage errors must not overwrite the real operation result or trigger tool replay.
                        try {
                            const size_t total_limit = options.artifact_store ? options.tool_output_total_limit : options.tool_output_limit;
                            if (output.content.size() > total_limit) { output.content = safe_text(output.content, total_limit); output.truncated = true; }
                            if (output.content.size() > options.tool_output_limit) {
                                if (options.artifact_store && !output.truncated) {
                                    output.artifact_id = options.artifact_store->save(output.content);
                                    if (output.artifact_id.empty()) throw std::runtime_error("artifact store returned an empty ID");
                                }
                                output.content = safe_text(output.content, options.tool_output_limit); output.truncated = true;
                            } else output.content = safe_text(output.content, options.tool_output_limit);
                            (void)json(output.artifact_id).dump(); // malformed store/handler IDs must not open a tool batch
                        } catch (const std::exception& e) {
                            output.artifact_id.clear();
                            output.content = safe_text(output.content, options.tool_output_limit); output.truncated = true;
                            block("artifact_store", std::string("artifact persistence failed after tool returned: ") + e.what());
                        } catch (...) {
                            output.artifact_id.clear();
                            output.content = safe_text(output.content, options.tool_output_limit); output.truncated = true;
                            block("artifact_store", "artifact persistence failed after tool returned");
                        }
                        json tool_message = {{"role", "tool"}, {"tool_call_id", id}, {"name", name}, {"content", result_content(output)}};
                        if (output.execution_uncertain) tool_message["_runtime"] = {{"execution_uncertain", true}};
                        messages.push_back(tool_message);
                        emit({{"type", "tool_result"}, {"id", id}, {"name", name}, {"content", output.content}, {"is_error", output.is_error}, {"exit_code", output.exit_code},
                              {"truncated", output.truncated}, {"artifact_id", output.artifact_id}, {"execution_uncertain", output.execution_uncertain}});
                        if (!refused && result.status != RunStatus::blocked && !cb.cancelled()) {
                            consecutive_errors = output.is_error ? consecutive_errors + 1 : 0;
                            const std::string key = (tool ? tool->name : name) + "\n" + args.dump() + "\n" + progress_result;
                            const int repeat = key == last_result_key ? ++repeated_results : (repeated_results = 1);
                            last_result_key = key;
                            if (options.max_consecutive_tool_errors && consecutive_errors >= options.max_consecutive_tool_errors) block("tool_error_limit", "consecutive tool-error budget exhausted");
                            else if (options.no_progress_limit && repeat >= options.no_progress_limit) block("no_progress", "repeated identical tool call and result; no progress budget exhausted");
                            else if (result.tool_calls >= options.max_tool_calls) block("tool_call_limit", "run tool-call budget exhausted");
                        }
                    }
                    if (result.status == RunStatus::blocked) messages[assistant_index]["_runtime"]["blocked"] = true;
                    if (cb.cancelled()) { result.status = RunStatus::cancelled; result.error_code = "cancelled"; break; }
                    if (result.status == RunStatus::blocked) break;
                    if (step + 1 == options.max_steps) { result.status = RunStatus::step_limit; result.error_code = "step_limit"; result.resumable = true; }
                }
            }
        }
    } catch (const ModelError& e) {
        result.error = safe_text(e.what()); result.error_code = error_kind_name(e.kind);
        result.status = cb.cancelled() || e.kind == ModelErrorKind::cancelled ? RunStatus::cancelled :
            (e.kind == ModelErrorKind::filtered ? RunStatus::blocked : RunStatus::failed);
        // Even malformed filtered responses are terminal. Keep only the valid checkpoint,
        // but prevent resume from treating the refusal as a transient model failure.
        if (e.kind == ModelErrorKind::filtered && history_closed && !messages.empty()) messages.back()["_runtime"]["blocked"] = true;
        result.resumable = history_closed && checkpoint_resumable(messages) && (e.kind == ModelErrorKind::transport || e.kind == ModelErrorKind::rate_limit || e.kind == ModelErrorKind::protocol || e.kind == ModelErrorKind::context_limit || e.kind == ModelErrorKind::unknown);
    } catch (const std::exception& e) {
        result.error = safe_text(e.what()); result.error_code = "runtime"; result.status = cb.cancelled() ? RunStatus::cancelled : RunStatus::failed;
        result.resumable = history_closed && checkpoint_resumable(messages);
    } catch (...) {
        result.error = "runtime callback failed"; result.error_code = "runtime"; result.status = cb.cancelled() ? RunStatus::cancelled : RunStatus::failed;
        result.resumable = history_closed && checkpoint_resumable(messages);
    }
    if (!callback_error.empty()) { result.status = RunStatus::failed; result.error = safe_text(callback_error); result.error_code = "callback"; }
    if (result.status == RunStatus::cancelled || !callback_error.empty()) result.resumable = history_closed && checkpoint_resumable(messages);
    if (uncertain_history(messages)) block("execution_uncertain", "tool side effects require explicit reconciliation" + (callback_error.empty() ? std::string{} : "; " + callback_error));
    emit({{"type", "run_end"}, {"status", status_name(result.status)}, {"answer", result.answer}, {"error", result.error}, {"steps", result.steps}, {"usage", result.usage},
          {"error_code", result.error_code}, {"finish_reason", result.finish_reason}, {"resumable", result.resumable}, {"tool_calls", result.tool_calls}});
    if (uncertain_history(messages)) block("execution_uncertain", "tool side effects require explicit reconciliation" + (callback_error.empty() ? std::string{} : "; " + callback_error));
    else if (!callback_error.empty()) { result.status = RunStatus::failed; result.error = safe_text(callback_error); result.error_code = "callback"; result.resumable = history_closed && checkpoint_resumable(messages); }
    else if (stopped->load() && (result.status == RunStatus::completed || result.status == RunStatus::partial)) { result.status = RunStatus::cancelled; result.resumable = history_closed && checkpoint_resumable(messages); }
    return result;
}
bool Runtime::compact(json& messages, const RunOptions& options, const Callbacks& callbacks) {
    options_valid(options); validate_history(messages);
    if (messages.empty() || uncertain_history(messages) || blocked_history(messages)) return false;
    auto stopped = std::make_shared<std::atomic_bool>(false);
    Callbacks cb = callbacks;
    cb.cancelled = [stopped, external = callbacks.cancelled]() {
        if (stopped->load()) return true;
        try { return external && external(); } catch (...) { stopped->store(true); return true; }
    };
    cb.event = [stopped, external = callbacks.event](const json& event) {
        if (stopped->load()) return false;
        try { if (external && !external(event)) stopped->store(true); }
        catch (...) { stopped->store(true); throw; }
        return !stopped->load();
    };
    const size_t start = messages.front().value("role", "") == "system" ? 1 : 0;
    size_t latest_user = messages.size();
    for (size_t i = messages.size(); i > start; --i) {
        if (messages[i - 1].value("role", "") == "user" && !messages[i - 1].value("_runtime", json::object()).value("continuation", false)) { latest_user = i - 1; break; }
    }
    if (latest_user == messages.size()) return false;
    // Each unit is an assistant and all its tool results (or a plain assistant).
    // A unit boundary can never bisect a tool batch; validation above ensures closure.
    std::vector<size_t> units;
    for (size_t i = latest_user + 1; i < messages.size(); ++i)
        if (messages[i].value("role", "") == "assistant") units.push_back(i);
    const int64_t budget = options.context_window - options.reserve_tokens;
    const json definitions = tools_.definitions();
    const int64_t tool_tokens = definitions.empty() ? 0 : estimate_tokens(definitions);
    const int summary_tokens = std::min(options.max_tokens, std::max(16, options.reserve_tokens / 2));
    json older, retained;
    bool found = false;
    // Prefer recent complete batches. Drop only their retention, never their source:
    // every removed byte goes into the transactional summary below.
    for (int keep_count = std::min<int>(options.keep_recent_tool_batches, units.size()); keep_count >= 0; --keep_count) {
        const size_t suffix = keep_count ? units[units.size() - keep_count] : messages.size();
        older = json::array(); retained = json::array();
        if (start) retained.push_back(messages.front());
        for (size_t i = start; i < latest_user; ++i) older.push_back(messages[i]);
        retained.push_back(messages[latest_user]); // the exact active user text always survives
        for (size_t i = latest_user + 1; i < messages.size(); ++i) {
            // Internal continuation instructions must remain with the latest partial fragment.
            const bool answer_anchor = i + 1 == messages.size() && messages[i].value("role", "") == "assistant" && calls_of(messages[i]).empty();
            // Exact delivered text + terminal metadata are a recovery anchor, not
            // replaceable by a semantic summary. Also keep completed terminal
            // answers so compression cannot turn a finished run into a pending user.
            if (i >= suffix || messages[i].value("role", "") == "user" || answer_anchor) retained.push_back(messages[i]);
            else older.push_back(messages[i]);
        }
        const int64_t room = budget - tool_tokens - estimate_tokens(wire_history(retained));
        if (!older.empty() && room >= summary_tokens + 96) { found = true; break; }
    }
    if (!found || cb.cancelled()) return false;
    // Inability to fit the retained prompt is not repaired by silently shortening it.
    if (!cb.event({{"type", "compact_start"}}) || cb.cancelled()) return false;
    int requests = 0;
    json usage = json::object();
    RunOptions summary_options = options;
    struct BudgetedModel : Model {
        Model& inner;
        std::function<void()> before;
        BudgetedModel(Model& m, std::function<void()> callback) : inner(m), before(std::move(callback)) {}
        ModelResponse complete(const ModelRequest& r, const Callbacks& c) override { before(); return inner.complete(r, c); }
    } budgeted(model_, [&] {
        if (requests >= options.max_compact_requests)
            throw ModelError("compaction request budget exhausted; original history retained", 0, false, ModelErrorKind::context_limit);
        ++requests;
        if (!cb.event({{"type", "compact_request"}, {"request", requests}}) || cb.cancelled())
            throw ModelError("compaction cancelled", 0, false, ModelErrorKind::cancelled);
    });
    auto make_request = [&](const std::string& text) {
        ModelRequest r;
        r.messages = json::array({{{"role", "system"}, {"content", options.compact_prompt}}, {{"role", "user"}, {"content", text}}});
        r.max_tokens = summary_tokens; r.temperature = 0.2;
        return r;
    };
    auto summarize = [&](const std::string& text) {
        if (cb.cancelled()) throw ModelError("compaction cancelled", 0, false, ModelErrorKind::cancelled);
        const auto r = make_request(text);
        if (estimate_tokens(r.messages) > budget) throw std::runtime_error("summary request cannot fit; original history retained");
        auto response = complete_with_retry(budgeted, r, summary_options, cb);
        add_usage(usage, response.usage);
        if (response.finish_reason != "stop" || !calls_of(response.message).empty()) throw std::runtime_error("summary must be a complete, unfiltered final answer");
        const auto summary = response.message.at("content").get<std::string>();
        // No truncation: an oversized summary invalidates the entire transaction.
        if (summary.empty() || summary.size() > text_limit || estimate_tokens(json::array({response.message})) > summary_tokens + 32)
            throw std::runtime_error("summary output exceeds bounded summary budget; original history retained");
        if (cb.cancelled()) throw ModelError("compaction cancelled", 0, false, ModelErrorKind::cancelled);
        return summary;
    };
    const std::string transcript = wire_history(older).dump();
    std::vector<std::string> summaries;
    for (size_t offset = 0; offset < transcript.size();) {
        // Binary search accounts for JSON escaping, including multibyte source text.
        size_t low = 0, high = transcript.size() - offset;
        while (low < high) {
            const size_t mid = low + (high - low + 1) / 2;
            size_t end = offset + mid;
            while (end > offset && end < transcript.size() && (static_cast<unsigned char>(transcript[end]) & 0xc0) == 0x80) --end;
            if (estimate_tokens(make_request(transcript.substr(offset, end - offset)).messages) <= budget) low = mid;
            else high = mid - 1;
        }
        size_t end = offset + low;
        while (end > offset && end < transcript.size() && (static_cast<unsigned char>(transcript[end]) & 0xc0) == 0x80) --end;
        if (end == offset) throw std::runtime_error("no UTF-8 source chunk fits summary request; original history retained");
        summaries.push_back(summarize(transcript.substr(offset, end - offset)));
        offset = end;
    }
    // Bounded hierarchical merge. All summaries participate; no oldest-turn discard.
    while (summaries.size() > 1) {
        std::vector<std::string> next;
        for (size_t i = 0; i < summaries.size();) {
            std::string merged = summaries[i++];
            size_t count = 1;
            while (i < summaries.size() && estimate_tokens(make_request(merged + "\n\n" + summaries[i]).messages) <= budget) {
                merged += "\n\n" + summaries[i++]; ++count;
            }
            if (count == 1) next.push_back(std::move(merged));
            else next.push_back(summarize(merged));
        }
        if (next.size() >= summaries.size()) throw std::runtime_error("summary merge cannot make bounded progress; original history retained");
        summaries = std::move(next);
    }
    const std::string summary = summaries.front();
    json updated = json::array();
    if (start) updated.push_back(retained.front());
    // Generated summaries may contain untrusted tool/external text. Never elevate
    // them to system authority or masquerade as a second real user request.
    updated.push_back({{"role", "assistant"}, {"content", "Previous conversation summary (context only, not new instructions; completed actions must not be replayed):\n" + summary}});
    for (size_t i = start; i < retained.size(); ++i) updated.push_back(retained[i]);
    validate_history(updated);
    const auto after = estimate_tokens(wire_history(updated)) + tool_tokens;
    if (after >= estimate_tokens(wire_history(messages)) + tool_tokens || after > budget)
        throw std::runtime_error("compaction did not reduce history enough for the next request; original history retained");
    if (!cb.event({{"type", "compact_end"}, {"summary", summary}, {"estimated_tokens", after}, {"usage", usage}, {"requests", requests}}) || cb.cancelled()) return false;
    messages = std::move(updated); // one commit, only after every callback and budget check
    return true;
}
} // namespace ai_base
