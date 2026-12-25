#include "ai_base/extensions.hpp"
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <optional>
#include <poll.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#ifndef AI_BASE_VERSION
#define AI_BASE_VERSION "0.3.0"
#endif

namespace {
using namespace ai_base;
std::atomic<bool> interrupted{false};
std::atomic<bool> output_broken{false};
static_assert(std::atomic<bool>::is_always_lock_free, "SIGINT requires lock-free atomic");
void on_interrupt(int) { interrupted.store(true, std::memory_order_relaxed); }
std::string env(const char* name, const std::string& fallback = {}) {
    const char* value = std::getenv(name);
    return value && *value ? value : fallback;
}
// Strip terminal controls (including C1 encoded as UTF-8); retain ordinary UTF-8.
std::string terminal_text(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned char c = text[i];
        if (c >= 0xc2 && c <= 0xf4) {
            size_t length = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
            bool valid = i + length <= text.size();
            for (size_t j = 1; valid && j < length; ++j) {
                unsigned char continuation = text[i + j];
                valid = continuation >= 0x80 && continuation <= 0xbf;
            }
            if (valid) {
                unsigned char second = text[i + 1];
                if (c != 0xc2 || second > 0x9f) out.append(text, i, length);
                i += length - 1;
                continue;
            }
        }
        if (c == '\n' || c == '\t' || (c >= 0x20 && c != 0x7f && !(c >= 0x80 && c <= 0x9f)))
            out += static_cast<char>(c);
    }
    return out;
}
void diagnostic(const std::string& text) { std::cerr << terminal_text(text) << '\n'; }
void emit(const json& event) {
    // dump escapes ASCII controls; never write model strings directly in JSONL.
    std::cout << event.dump(-1, ' ', false, json::error_handler_t::replace) << '\n' << std::flush;
    if (!std::cout) {
        output_broken.store(true, std::memory_order_relaxed);
        throw std::runtime_error("stdout write failed (client disconnected)");
    }
}
const char* help_text = R"(ai-base — thin synchronous CLI
Usage: ai-base [options] [--] [PROMPT ...]
  --help, --version
  --base-url URL         OpenAI-compatible endpoint (AI_BASE_URL)
  --model NAME           Model name (AI_BASE_MODEL)
  --ca-file PATH         HTTPS PEM roots, replacing embedded roots (AI_BASE_CA_FILE)
  --cwd DIR              Workspace; restored session cwd takes precedence
  --data-dir DIR         Private session directory (AI_BASE_HOME)
  --session ID|last      Restore an existing session; otherwise create one
  --system FILE         Read the system prompt explicitly
  --max-steps N, --max-tokens N, --context-window N
  --temperature F, --top-p F   Sampling (default: temperature 0.2; top_p omitted)
  --extra-body JSON      Extra fields merged into the model request body
  --max-tool-calls N, --max-tool-errors N, --no-progress-limit N (0 disables)
  --tool-timeout N, --tool-output-limit N
  --artifact-dir DIR    Explicit private store for full tool output (adds artifact reader)
  --jsonl               stdin/stdout JSONL; diagnostics only on stderr
  --tools none|read-only|workspace  Default: none
  --shell               Explicit shell extension (not a sandbox)
  --tool-dir DIR        Explicit process-tool extension (not a sandbox)
  --skill-dir DIR       Explicit skill extension
  --no-stream, --auto-compact, --no-auto-compact (automatic compaction defaults ON)
  --yes                 APPROVE ALL requested capabilities without confirmation
Environment: AI_BASE_URL, AI_BASE_MODEL, AI_BASE_API_KEY, AI_BASE_CA_FILE, AI_BASE_HOME.
CLI options override environment. HTTPS verifies certificates and hostnames;
empty CA path uses embedded Mozilla public roots. No insecure mode or redirects.
Explicit PEM CA files REPLACE public roots; invalid files fail without fallback.
API keys are environment-only and never persisted. No --api-key option.
CA contents are not persisted either.
Human TTY: /help /new /session /compact, /resume /exit. Non-TTY: entire stdin is one prompt.
JSONL requests: {"type":"prompt","text":"..."}, {"type":"cancel"} (voice build:
cancels the in-flight run, process stays alive), {"type":"truncate_last_assistant",
"text":"..."} (voice build: replace/remove the last assistant message after barge-in),
{"type":"compact"},
  {"type":"reconcile","confirmed":true,"tool_call_id":"...","content":"observed actual outcome","exit_code":0},
  {"type":"resume"}, {"type":"new"}, {"type":"session"}. Wait for cli_run_end before another prompt.
Approval/ask responses MUST match the request_id of the outstanding request:
  {"type":"approval","request_id":"...","approved":true}
  {"type":"answer","request_id":"...","text":"..."}
No concurrent prompt/cancel processing during a run. SIGINT cancels via callbacks.
Exit: 0 success, 1 step limit/partial, 2 blocked/failure/protocol error, 130 cancellation.
)";
struct Config {
    OpenAIConfig model;
    RunOptions run;
    fs::path data_dir;
    fs::path system_file, artifact_dir;
    std::vector<fs::path> tool_dirs, skill_dirs;
    std::string session, tools = "none", prompt;
    bool jsonl = false, shell = false, yes = false, has_prompt = false, restore_requested = false;
};
int positive(const std::string& text, const std::string& option) {
    size_t used = 0;
    long long value;
    try { value = std::stoll(text, &used); }
    catch (...) { throw std::runtime_error(option + " expects a positive integer"); }
    if (used != text.size() || value <= 0 || value > 2147483647)
        throw std::runtime_error(option + " expects a positive integer");
    return static_cast<int>(value);
}
double ratio(const std::string& text, const std::string& option) {
    size_t used = 0;
    double value;
    try { value = std::stod(text, &used); }
    catch (...) { throw std::runtime_error(option + " expects a number"); }
    if (used != text.size() || !std::isfinite(value) || value < 0)
        throw std::runtime_error(option + " expects a non-negative finite number");
    return value;
}
bool jsonl_mode(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") break;
        if (a == "--jsonl") return true;
        if (a == "--base-url" || a == "--model" || a == "--cwd" || a == "--data-dir" ||
            a == "--session" || a == "--system" || a == "--max-steps" || a == "--max-tokens" ||
            a == "--temperature" || a == "--top-p" ||
            a == "--context-window" || a == "--extra-body" ||
            a == "--tools" || a == "--tool-dir" || a == "--skill-dir" ||
            a == "--ca-file" || a == "--max-tool-calls" || a == "--max-tool-errors" ||
            a == "--no-progress-limit" || a == "--tool-timeout" || a == "--tool-output-limit" || a == "--artifact-dir") ++i;
    }
    return false;
}
Config parse(int argc, char** argv) {
    Config c;
    c.model.base_url = env("AI_BASE_URL", c.model.base_url);
    c.model.model = env("AI_BASE_MODEL", c.model.model);
    c.model.api_key = env("AI_BASE_API_KEY");
    c.model.ca_file = env("AI_BASE_CA_FILE");
    std::string home = env("HOME");
    c.data_dir = env("AI_BASE_HOME", home.empty() ? "" : home + "/.local/share/ai-base");
    bool positional = false;
    c.jsonl = jsonl_mode(argc, argv);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + a);
            return argv[i];
        };
        if (!positional && a == "--") { positional = true; continue; }
        if (!positional && a == "--help") {
            if (c.jsonl) emit({{"type", "help"}, {"text", help_text}}); else std::cout << help_text;
            std::exit(0);
        }
        if (!positional && a == "--version") {
            if (c.jsonl) emit({{"type", "version"}, {"version", AI_BASE_VERSION}});
            else std::cout << "ai-base " AI_BASE_VERSION "\n";
            std::exit(0);
        }
        if (!positional && a == "--base-url") c.model.base_url = value();
        else if (!positional && a == "--model") c.model.model = value();
        else if (!positional && a == "--ca-file") c.model.ca_file = value();
        else if (!positional && a == "--cwd") c.run.cwd = value();
        else if (!positional && a == "--data-dir") c.data_dir = value();
        else if (!positional && a == "--session") { c.session = value(); c.restore_requested = true; }
        else if (!positional && a == "--system") c.system_file = value();
        else if (!positional && a == "--max-steps") c.run.max_steps = positive(value(), a);
        else if (!positional && a == "--max-tokens") c.run.max_tokens = positive(value(), a);
        else if (!positional && a == "--temperature") c.run.temperature = ratio(value(), a);
        else if (!positional && a == "--top-p") c.run.top_p = ratio(value(), a);
        else if (!positional && a == "--extra-body") {
            json body_json;
            try { body_json = json::parse(value()); }
            catch (const std::exception& e) { throw std::runtime_error(std::string("--extra-body is not valid JSON: ") + e.what()); }
            if (!body_json.is_object()) throw std::runtime_error("--extra-body must be a JSON object");
            c.model.extra_body = std::move(body_json);
        }
        else if (!positional && a == "--context-window") c.run.context_window = positive(value(), a);
        else if (!positional && a == "--max-tool-calls") c.run.max_tool_calls = positive(value(), a);
        else if (!positional && a == "--max-tool-errors") c.run.max_consecutive_tool_errors = positive(value(), a);
        else if (!positional && a == "--no-progress-limit") { auto v = value(); c.run.no_progress_limit = v == "0" ? 0 : positive(v, a); }
        else if (!positional && a == "--tool-timeout") c.run.tool_timeout_seconds = positive(value(), a);
        else if (!positional && a == "--tool-output-limit") c.run.tool_output_limit = static_cast<size_t>(positive(value(), a));
        else if (!positional && a == "--artifact-dir") c.artifact_dir = value();
        else if (!positional && a == "--no-auto-compact") c.run.auto_compact = false;
        else if (!positional && a == "--tools") c.tools = value();
        else if (!positional && a == "--tool-dir") c.tool_dirs.emplace_back(value());
        else if (!positional && a == "--skill-dir") c.skill_dirs.emplace_back(value());
        else if (!positional && a == "--shell") c.shell = true;
        else if (!positional && a == "--yes") c.yes = true;
        else if (!positional && a == "--jsonl") c.jsonl = true;
        else if (!positional && a == "--no-stream") c.model.stream = false;
        else if (!positional && a == "--auto-compact") c.run.auto_compact = true;
        else if (!positional && a.rfind("-", 0) == 0) throw std::runtime_error("unknown option: " + a);
        else {
            if (c.has_prompt) c.prompt += ' ';
            c.prompt += a;
            c.has_prompt = true;
        }
    }
    if (c.tools != "none" && c.tools != "read-only" && c.tools != "workspace")
        throw std::runtime_error("--tools expects none, read-only, or workspace");
    if (c.data_dir.empty()) throw std::runtime_error("set HOME, AI_BASE_HOME, or --data-dir");
    if (c.jsonl && c.has_prompt) throw std::runtime_error("--jsonl takes requests only from stdin");
    c.run.reserve_tokens = c.run.max_tokens;
    if (c.run.context_window <= c.run.reserve_tokens)
        throw std::runtime_error("--context-window must exceed --max-tokens");
    return c;
}
bool valid_session_id(const std::string& id) {
    if (id.empty() || id.size() > 128 || id == "last") return false;
    for (unsigned char c : id)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '-' || c == '_')) return false;
    return true;
}
class Session {
    fs::path data_;
    FileSessionStore store_;
    std::unique_ptr<SessionLease> lock_;
    json document_;
public:
    Session(const fs::path& data, const std::string& requested, bool restore_requested, RunOptions& opts)
        : data_(fs::absolute(data).lexically_normal()), store_(prepare(data_) / "sessions") {
        std::string id = requested;
        if (id == "last") {
            id = read_workspace_text(data_, "last-session", 256);
            while (!id.empty() && (id.back() == '\n' || id.back() == '\r')) id.pop_back();
        }
        if (restore_requested) {
            if (!valid_session_id(id)) throw std::runtime_error("invalid session id");
            lock_ = store_.acquire(id);
            if (!fs::exists(store_.root() / (id + ".json"))) {
                // Named session without a saved document: create it fresh under the
                // requested id instead of failing on the missing file.
                if (!fs::is_directory(opts.cwd)) throw std::runtime_error("--cwd is not a directory");
                opts.cwd = fs::canonical(opts.cwd);
                document_ = {{"id", id}, {"cwd", opts.cwd.string()}, {"version", 1}, {"messages", json::array()}};
                document_["state"] = "ready";
                return;
            }
            json loaded = store_.load(id);
            if (!loaded.is_object() || loaded.value("id", std::string{}) != id ||
                !loaded.contains("version") || loaded.at("version") != 1 ||
                !loaded.contains("cwd") || !loaded.at("cwd").is_string() ||
                !loaded.contains("messages") || !loaded.at("messages").is_array())
                throw std::runtime_error("invalid or unsupported session document");
            fs::path cwd = loaded.at("cwd").get<std::string>();
            if (!cwd.is_absolute() || !fs::is_directory(cwd)) throw std::runtime_error("invalid restored session cwd");
            for (const auto& m : loaded.at("messages"))
                if (!m.is_object() || !m.contains("role") || !m.at("role").is_string())
                    throw std::runtime_error("invalid session messages");
            validate_history(loaded.at("messages"));
            opts.cwd = fs::canonical(cwd); // Restoration intentionally outranks --cwd.
            document_ = std::move(loaded);
            document_["cwd"] = opts.cwd.string();
        } else {
            if (!fs::is_directory(opts.cwd)) throw std::runtime_error("--cwd is not a directory");
            opts.cwd = fs::canonical(opts.cwd);
            fresh(opts.cwd);
        }
    }
    static fs::path prepare(const fs::path& data) {
        FileSessionStore secured(data);
        FileSessionStore sessions(data / "sessions");
        return secured.root();
    }
    void fresh(const fs::path& cwd) {
        std::string id = make_id();
        if (!valid_session_id(id)) throw std::runtime_error("runtime generated an invalid session id");
        // Defensive collision check: never overwrite an existing session.
        if (fs::exists(store_.root() / (id + ".json"))) throw std::runtime_error("session id collision");
        lock_ = store_.acquire(id);
        if (fs::exists(store_.root() / (id + ".json"))) throw std::runtime_error("session id collision");
        document_ = {{"id", id}, {"cwd", cwd.string()}, {"version", 1}, {"messages", json::array()}};
        document_["state"] = "ready";
        save();
    }
    bool interrupted_checkpoint() const { return document_.value("state", "") == "running"; }
    bool can_resume() const { return !interrupted_checkpoint() && document_.value("last_run", json::object()).value("resumable", false) && resumable_history(document_.at("messages")); }
    void begin_run() { document_["state"] = "running"; document_["last_run"] = {{"resumable", false}}; save(); }
    void record_result(const RunResult& r) {
        document_["state"] = status_name(r.status);
        document_["last_run"] = {{"status", status_name(r.status)}, {"resumable", r.resumable}, {"error_code", r.error_code}, {"finish_reason", r.finish_reason}};
    }
    void reconcile(const std::string& id, const ToolResult& confirmed) {
        if (interrupted_checkpoint()) throw std::runtime_error("unrecorded crash outcome cannot be inferred");
        json updated = document_;
        reconcile_tool_result(updated.at("messages"), id, confirmed);
        updated["state"] = "failed";
        updated["last_run"] = {{"status", "failed"}, {"error_code", "reconciled"}, {"resumable", resumable_history(updated.at("messages"))}};
        store_.save(updated); // no tools executed; save before committing the confirmation
        document_.swap(updated);
    }
    json& messages() { return document_.at("messages"); }
    json info() const { return {{"type", "session"}, {"id", document_.at("id")},
        {"cwd", document_.at("cwd")}, {"version", 1}, {"message_count", document_.at("messages").size()}}; }
    void save() {
        store_.save(document_);
        write_workspace_text(data_, "last-session", document_.at("id").get<std::string>() + "\n");
    }
};

// One input owner. peek/consume ensures an out-of-order prompt is never consumed
// as an approval or answer. Protocol faults are fatal, rather than replaying it.
class Input {
    std::string buffer_;
    std::optional<std::string> next_;
    bool eof_ = false;
public:
    const std::optional<std::string>& peek() {
        while (!next_) {
            size_t newline = buffer_.find('\n');
            if (newline != std::string::npos) {
                next_ = buffer_.substr(0, newline);
                buffer_.erase(0, newline + 1);
                if (!next_->empty() && next_->back() == '\r') next_->pop_back();
                break;
            }
            if (interrupted.load(std::memory_order_relaxed)) return next_;
            if (eof_) {
                if (!buffer_.empty()) { next_ = std::move(buffer_); buffer_.clear(); }
                break;
            }
            pollfd pfd{STDIN_FILENO, POLLIN, 0};
            int result = ::poll(&pfd, 1, 100);
            if (result < 0) { if (errno == EINTR) continue; throw std::runtime_error("stdin poll failed"); }
            if (result == 0) continue;
            char bytes[4096];
            ssize_t n = ::read(STDIN_FILENO, bytes, sizeof(bytes));
            if (n < 0) { if (errno == EINTR) continue; throw std::runtime_error("stdin read failed"); }
            if (n == 0) eof_ = true;
            else buffer_.append(bytes, static_cast<size_t>(n));
            if (buffer_.size() > 2 * 1024 * 1024) throw std::runtime_error("stdin line exceeds 2 MiB");
        }
        return next_;
    }
    std::optional<std::string> take() { auto line = peek(); next_.reset(); return line; }
    std::string read_all() {
        // Used only as the first input operation in human non-TTY mode.
        std::string text;
        while (!interrupted.load(std::memory_order_relaxed)) {
            pollfd pfd{STDIN_FILENO, POLLIN, 0};
            int result = ::poll(&pfd, 1, 100);
            if (result < 0) { if (errno == EINTR) continue; throw std::runtime_error("stdin poll failed"); }
            if (result == 0) continue;
            char bytes[4096];
            ssize_t n = ::read(STDIN_FILENO, bytes, sizeof(bytes));
            if (n < 0) { if (errno == EINTR) continue; throw std::runtime_error("stdin read failed"); }
            if (n == 0) break;
            text.append(bytes, static_cast<size_t>(n));
            if (text.size() > 2 * 1024 * 1024) throw std::runtime_error("stdin prompt exceeds 2 MiB");
        }
        return text;
    }
};
int exit_status(RunStatus s) {
    switch (s) {
        case RunStatus::completed: return 0;
        case RunStatus::step_limit: return 1;
        case RunStatus::cancelled: return 130;
        case RunStatus::partial: return 1;
        case RunStatus::blocked: return 2;
        case RunStatus::failed: return 2;
    }
    return 2;
}
class Application {
    Config config_;
    Input input_;
    Session session_;
    ToolRegistry tools_;
    std::unique_ptr<FileArtifactStore> artifacts_;
    OpenAIModel model_;
    Runtime runtime_;
    bool tty_ = ::isatty(STDIN_FILENO) && ::isatty(STDERR_FILENO);
    std::string protocol_error_;
    std::atomic<bool> protocol_cancelled_{false};
    bool streamed_text_ = false;
    unsigned long request_serial_ = 0;
    // Voice build: prompt runs on a worker thread so the input loop can accept
    // in-band "cancel" while a run is in flight (the process stays alive).
    std::thread worker_;
    std::atomic<bool> run_cancelled_{false};
    std::atomic<bool> run_finished_{true};
    int worker_code_ = 0;
    int code_ = 0;
public:
    ~Application() { if (worker_.joinable()) worker_.join(); }
    explicit Application(Config config) : config_(std::move(config)),
        session_(config_.data_dir, config_.session, config_.restore_requested, config_.run),
        model_(config_.model), runtime_(model_, tools_) {
        if (!config_.system_file.empty()) config_.run.system_prompt = read_text(config_.system_file);
        if (config_.tools != "none") register_workspace_tools(tools_, config_.tools == "workspace");
        if (config_.shell) register_shell_tool(tools_);
        if (!config_.artifact_dir.empty()) {
            artifacts_ = std::make_unique<FileArtifactStore>(config_.artifact_dir);
            config_.run.artifact_store = artifacts_.get();
            register_artifact_tool(tools_, *artifacts_);
        }
        for (const auto& dir : config_.tool_dirs) register_process_tools(tools_, fs::absolute(dir));
        for (const auto& dir : config_.skill_dirs)
            config_.run.system_prompt += "\n" + register_skill_tools(tools_, fs::absolute(dir));
        // Ask is explicitly assembled only when extensions are enabled.
        if (config_.tools != "none" || config_.shell || !config_.tool_dirs.empty() || !config_.skill_dirs.empty())
            register_ask_tool(tools_);
        if (config_.yes) diagnostic("WARNING: --yes approves ALL requested capabilities, including shell/process/workspace edits. This is not a sandbox.");
    }
    std::string request_id() { return "cli-" + std::to_string(++request_serial_); }
    json response(const std::string& type, const std::string& id) {
        const auto& line = input_.peek();
        if (!line) {
            if (interrupted.load(std::memory_order_relaxed)) return json();
            protocol_error_ = "EOF while waiting for " + type + " response " + id;
        } else {
            try {
                json result = json::parse(*line);
                if (!result.is_object() || result.value("type", std::string{}) != type ||
                    result.value("request_id", std::string{}) != id ||
                    (type == "approval" && (!result.contains("approved") || !result.at("approved").is_boolean())) ||
                    (type == "answer" && (!result.contains("text") || !result.at("text").is_string())))
                    throw std::runtime_error("type/request_id/payload mismatch");
                input_.take();
                return result;
            } catch (const std::exception& e) {
                protocol_error_ = "out-of-order or invalid " + type + " response for " + id + ": " + e.what();
            }
        }
        protocol_cancelled_.store(true, std::memory_order_relaxed);
        throw std::runtime_error(protocol_error_);
    }
    Callbacks callbacks() {
        Callbacks cb;
        cb.cancelled = [this] { return interrupted.load(std::memory_order_relaxed) ||
            output_broken.load(std::memory_order_relaxed) || protocol_cancelled_.load(std::memory_order_relaxed) ||
            run_cancelled_.load(std::memory_order_relaxed); };
        cb.event = [this](const json& event) {
            if (config_.jsonl) emit(event); // Runtime events are unmodified.
            else human_event(event);
            return !interrupted.load(std::memory_order_relaxed) && protocol_error_.empty();
        };
        cb.approve = [this](const std::string& name, const json& args) {
            if (interrupted.load(std::memory_order_relaxed) || protocol_cancelled_.load(std::memory_order_relaxed)) return false;
            if (config_.yes) return true;
            if (config_.jsonl) {
                std::string id = request_id();
                emit({{"type", "approval_request"}, {"request_id", id}, {"tool", name}, {"arguments", args}});
                json r = response("approval", id);
                return !interrupted.load(std::memory_order_relaxed) && r.is_object() && r.at("approved").get<bool>();
            }
            if (!tty_) { diagnostic("Approval denied (non-TTY): " + name); return false; }
            diagnostic("Approve " + name + " " + args.dump() + "? [y/N]");
            auto line = input_.take();
            return !interrupted.load(std::memory_order_relaxed) && line && (*line == "y" || *line == "yes");
        };
        cb.ask = [this](const json& question) {
            if (interrupted.load(std::memory_order_relaxed) || protocol_cancelled_.load(std::memory_order_relaxed)) return std::string{};
            if (config_.jsonl) {
                std::string id = request_id();
                emit({{"type", "ask_request"}, {"request_id", id}, {"question", question}});
                json r = response("answer", id);
                return r.is_object() ? r.at("text").get<std::string>() : std::string{};
            }
            if (!tty_) { diagnostic("Ask unavailable in non-TTY human mode; use --jsonl."); return std::string{}; }
            diagnostic("Question: " + question.dump());
            return input_.take().value_or("");
        };
        return cb;
    }
    void human_event(const json& e) {
        if (!e.is_object() || !e.contains("type") || !e.at("type").is_string()) return;
        std::string type = e.at("type").get<std::string>();
        if ((type == "content_delta" || type == "text_delta" || type == "delta") && e.contains("text") && e.at("text").is_string()) {
            std::cout << terminal_text(e.at("text").get<std::string>()) << std::flush;
            streamed_text_ = true;
            if (!std::cout) {
                output_broken.store(true, std::memory_order_relaxed);
                throw std::runtime_error("stdout write failed (client disconnected)");
            }
        } else if (type == "tool_start" || type == "tool_end" || type == "tool_result" || type == "tool_output") {
            // No raw tool output printed; names/statuses are sanitized too.
            std::string name;
            if (e.contains("name") && e.at("name").is_string()) name = e.at("name").get<std::string>();
            else if (e.contains("tool") && e.at("tool").is_string()) name = e.at("tool").get<std::string>();
            diagnostic("[" + type + "] " + name);
        }
    }
    void show_session() {
        json info = session_.info();
        if (config_.jsonl) emit(info);
        else diagnostic("Session " + info.at("id").get<std::string>() + " | " + info.at("cwd").get<std::string>());
    }
    int prompt(const std::string& text) { return execute(&text); }
    int resume() { return execute(nullptr); }
    void settleFinishedRun() {
        if (worker_.joinable() && run_finished_.load(std::memory_order_acquire)) {
            worker_.join();
            code_ = worker_code_;
        }
    }
    bool runActive() const { return worker_.joinable() && !run_finished_.load(std::memory_order_acquire); }
    int execute(const std::string* text) {
        streamed_text_ = false;
        protocol_error_.clear();
        protocol_cancelled_.store(false, std::memory_order_relaxed);
        RunResult result;
        bool preserve_checkpoint = false;
        if (config_.jsonl) emit({{"type", "cli_run_start"}, {"session_id", session_.info().at("id")}});
        try {
            if (session_.interrupted_checkpoint()) {
                preserve_checkpoint = true; result.status = RunStatus::blocked; result.error_code = "execution_interrupted";
                result.error = "restored running session has an unknown outcome; create a new session rather than replaying";
            } else if (!text && !session_.can_resume()) {
                result.status = RunStatus::blocked; result.error_code = "not_resumable"; result.error = "session is not a safe resumable checkpoint";
            } else {
                session_.begin_run();
                result = text ? runtime_.run(session_.messages(), *text, config_.run, callbacks()) : runtime_.resume(session_.messages(), config_.run, callbacks());
            }
        }
        catch (const std::exception& e) { result.error = e.what(); result.status = RunStatus::failed; }
        if (!protocol_error_.empty()) { result.status = RunStatus::failed; result.error = protocol_error_; }
        else if (output_broken.load(std::memory_order_relaxed)) { result.status = RunStatus::failed; result.error = "stdout disconnected"; }
        else if (interrupted.load(std::memory_order_relaxed)) result.status = RunStatus::cancelled;
        // Save even failed/cancelled/partial runs. Persistence failure is not success.
        try { if (!preserve_checkpoint) { session_.record_result(result); session_.save(); } }
        catch (const std::exception& e) { result.resumable = false; result.error_code = "persistence"; result.status = RunStatus::failed; result.error = "session save failed: " + std::string(e.what()); }
        if (output_broken.load(std::memory_order_relaxed)) { diagnostic(result.error); return 2; }
        if (config_.jsonl) emit({{"type", "cli_run_end"}, {"status", status_name(result.status)},
            {"answer", result.answer}, {"error", result.error}, {"steps", result.steps}, {"usage", result.usage},
            {"error_code", result.error_code}, {"finish_reason", result.finish_reason}, {"resumable", result.resumable}, {"tool_calls", result.tool_calls}});
        else {
            if (!streamed_text_) std::cout << terminal_text(result.answer);
            std::cout << '\n' << std::flush;
            if (!std::cout) { output_broken.store(true, std::memory_order_relaxed); diagnostic("stdout write failed"); return 2; }
            if (result.status != RunStatus::completed) diagnostic(std::string(status_name(result.status)) + ": " + result.error);
        }
        return exit_status(result.status);
    }
    int reconcile(const json& request) {
        if (!request.contains("confirmed") || request["confirmed"] != true || !request.contains("tool_call_id") ||
            !request["tool_call_id"].is_string() || !request.contains("content") || !request["content"].is_string())
            throw std::runtime_error("reconcile requires explicit confirmed=true, tool_call_id and observed content");
        ToolResult confirmed{request["content"].get<std::string>()};
        if (request.contains("exit_code")) {
            if (!request["exit_code"].is_number_integer() || request["exit_code"] < INT32_MIN || request["exit_code"] > INT32_MAX)
                throw std::runtime_error("reconcile exit_code must be a bounded integer");
            confirmed.exit_code = request["exit_code"].get<int>();
        }
        if (request.contains("is_error")) {
            if (!request["is_error"].is_boolean()) throw std::runtime_error("reconcile is_error must be boolean");
            confirmed.is_error = request["is_error"].get<bool>();
        }
        bool ok = false; std::string error;
        try { session_.reconcile(request["tool_call_id"].get<std::string>(), confirmed); ok = true; }
        catch (const std::exception& e) { error = e.what(); }
        emit({{"type", "cli_reconcile_end"}, {"ok", ok}, {"error", error}, {"resumable", ok && session_.can_resume()}});
        return ok ? 0 : 2;
    }
    int compact() {
        protocol_error_.clear();
        protocol_cancelled_.store(false, std::memory_order_relaxed);
        bool ok = false;
        std::string error;
        try { if (session_.interrupted_checkpoint()) throw std::runtime_error("cannot compact an interrupted execution checkpoint"); ok = runtime_.compact(session_.messages(), config_.run, callbacks()); }
        catch (const std::exception& e) { error = e.what(); }
        if (!protocol_error_.empty()) { ok = false; error = protocol_error_; }
        bool save_failed = false;
        try { session_.save(); }
        catch (const std::exception& e) { ok = false; save_failed = true; error = "session save failed: " + std::string(e.what()); }
        int code = save_failed || !protocol_error_.empty() || output_broken.load(std::memory_order_relaxed) ? 2 :
            interrupted.load(std::memory_order_relaxed) ? 130 : ok ? 0 : 2;
        if (output_broken.load(std::memory_order_relaxed)) { diagnostic("stdout disconnected"); return 2; }
        if (config_.jsonl) emit({{"type", "cli_compact_end"}, {"ok", code == 0}, {"error", error}});
        else diagnostic(code == 0 ? "Session compacted." : "Compaction failed/cancelled: " + error);
        return code;
    }
    int start() {
        if (config_.has_prompt) { settleFinishedRun(); return prompt(config_.prompt); }
        if (!config_.jsonl && !tty_) {
            std::string text = input_.read_all();
            if (interrupted.load(std::memory_order_relaxed)) return 130;
            if (text.empty()) return 0;
            code_ = prompt(text); return code_;
        }
        show_session();
        while (!interrupted.load(std::memory_order_relaxed)) {
            if (!config_.jsonl) { std::cerr << "> " << std::flush; }
            auto line = input_.take();
            if (!line) {
                // EOF/SIGINT with a run still in flight: cancel it so the join below is prompt.
                if (runActive()) run_cancelled_.store(true);
                break;
            }
            if (config_.jsonl) {
                json request = json::parse(*line);
                if (!request.is_object() || !request.contains("type") || !request.at("type").is_string())
                    throw std::runtime_error("JSONL request requires string type");
                settleFinishedRun(); // join a run that already finished on its own
                std::string type = request.at("type").get<std::string>();
                if (type == "prompt") {
                    if (!request.contains("text") || !request.at("text").is_string()) throw std::runtime_error("prompt requires string text");
                    if (runActive()) throw std::runtime_error("concurrent prompt during a run is not allowed; send cancel first");
                    std::string text = request.at("text").get<std::string>();
                    run_cancelled_.store(false);
                    run_finished_.store(false);
                    worker_code_ = 0;
                    // Capture by value: `text` dies at end of this loop iteration; a
                    // reference capture would let the worker read freed stack/heap.
                    worker_ = std::thread([this, text] {
                        try { worker_code_ = execute(&text); }
                        catch (const std::exception& e) { worker_code_ = 2; diagnostic(std::string("run failed: ") + e.what()); }
                        run_finished_.store(true, std::memory_order_release);
                    });
                } else if (type == "cancel") {
                    // Voice build: cancel the in-flight run in place; the process stays alive.
                    if (!runActive()) emit({{"type", "cli_cancel_end"}, {"ok", false}, {"error", "no active run"}});
                    else run_cancelled_.store(true);
                } else if (type == "truncate_last_assistant") {
                    // Voice build: barge-in bookkeeping — the user only heard `text` of the last reply.
                    if (runActive()) throw std::runtime_error("truncate during a run is not allowed");
                    bool ok = false; std::string error;
                    try {
                        const std::string spoken = request.value("text", std::string{});
                        json& msgs = session_.messages();
                        bool has_trailing_assistant = !msgs.empty() && msgs.back().is_object() &&
                            msgs.back().value("role", std::string{}) == "assistant";
                        if (spoken.empty()) {
                            // Nothing was heard: drop the partial reply, no-op if none saved.
                            if (has_trailing_assistant) msgs.erase(std::prev(msgs.end()));
                        } else {
                            json m = has_trailing_assistant ? msgs.back() : json{{"role", "assistant"}};
                            m["content"] = spoken;
                            if (has_trailing_assistant) msgs[msgs.size() - 1] = std::move(m);
                            else msgs.push_back(std::move(m));
                        }
                        session_.save();
                        ok = true;
                    } catch (const std::exception& e) { error = e.what(); }
                    emit({{"type", "cli_truncate_end"}, {"ok", ok}, {"error", error}});
                } else if (type == "resume") code_ = resume();
                else if (type == "reconcile") code_ = reconcile(request);
                else if (type == "compact") code_ = compact();
                else if (type == "new") { session_.fresh(config_.run.cwd); show_session(); code_ = 0; }
                else if (type == "session") show_session();
                else throw std::runtime_error("unexpected JSONL request type: " + type);
                // In-band cancel exits the run with 130 but must NOT end the process;
                // only SIGINT (interrupted), broken stdout or protocol faults do.
                if (!protocol_error_.empty() || output_broken.load(std::memory_order_relaxed)) break;
            } else {
                if (*line == "/exit") break;
                if (*line == "/help") { diagnostic(help_text); continue; }
                if (*line == "/session") { show_session(); continue; }
                if (*line == "/new") { session_.fresh(config_.run.cwd); show_session(); code_ = 0; continue; }
                if (*line == "/resume") { code_ = resume(); continue; }
                if (*line == "/compact") { code_ = compact(); continue; }
                if (line->empty()) continue;
                if (line->front() == '/') { diagnostic("Unknown command. Use /help."); continue; }
                settleFinishedRun();
                code_ = prompt(*line);
                if (code_ == 130 || output_broken.load(std::memory_order_relaxed)) break;
            }
        }
        settleFinishedRun();
        return interrupted.load(std::memory_order_relaxed) && code_ != 2 ? 130 : code_;
    }
};
} // namespace
int main(int argc, char** argv) {
    ::umask(0077);
    struct sigaction action{};
    action.sa_handler = on_interrupt;
    ::sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    if (::sigaction(SIGINT, &action, nullptr) != 0) { diagnostic("cannot install SIGINT handler"); return 2; }
    struct sigaction ignore_pipe{};
    ignore_pipe.sa_handler = SIG_IGN;
    ::sigemptyset(&ignore_pipe.sa_mask);
    if (::sigaction(SIGPIPE, &ignore_pipe, nullptr) != 0) { diagnostic("cannot handle SIGPIPE"); return 2; }
    bool jsonl = jsonl_mode(argc, argv);
    try { return Application(parse(argc, argv)).start(); }
    catch (const std::exception& e) {
        diagnostic(e.what());
        if (jsonl && !output_broken.load(std::memory_order_relaxed)) {
            try { emit({{"type", "cli_error"}, {"error", e.what()}}); } catch (...) {}
        }
        return !output_broken.load(std::memory_order_relaxed) && interrupted.load(std::memory_order_relaxed) ? 130 : 2;
    }
}
