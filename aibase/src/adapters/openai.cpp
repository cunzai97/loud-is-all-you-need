// HTTP transport and SSE parsing adapted from ic-design-agent-offline.
// Domain prompts, tools, sessions and text-to-tool fallback are not included.
#include "ai_base/adapters.hpp"
#include "httplib.h"
#include "bundled_ca.hpp"
#include <openssl/err.h>
#include <openssl/pem.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <mutex>
#include <cerrno>
#include <csignal>
#include <pthread.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <thread>

namespace ai_base {
namespace {
constexpr size_t body_limit = 16 * 1024 * 1024;
constexpr size_t content_limit = 4 * 1024 * 1024;
constexpr size_t argument_limit = 1024 * 1024;
struct Endpoint { std::string host, path, origin; int port = 80; bool secure = false; };
Endpoint endpoint(const std::string& url) {
    const bool secure = url.rfind("https://", 0) == 0;
    if ((!secure && url.rfind("http://", 0) != 0) || url.find_first_of("\r\n\t @?#") != std::string::npos)
        throw ModelError("invalid HTTP(S) base URL", 0, false, ModelErrorKind::configuration);
    const std::string rest = url.substr(secure ? 8 : 7);
    const size_t slash = rest.find('/');
    const std::string authority = rest.substr(0, slash);
    Endpoint out;
    out.secure = secure; out.port = secure ? 443 : 80;
    out.origin = std::string(secure ? "https://" : "http://") + authority;
    out.path = slash == std::string::npos ? "/v1" : rest.substr(slash);
    std::string port;
    if (!authority.empty() && authority.front() == '[') {
        const size_t end = authority.find(']');
        if (end == std::string::npos) throw ModelError("invalid IPv6 authority", 0, false, ModelErrorKind::configuration);
        out.host = authority.substr(1, end - 1);
        if (end + 1 < authority.size()) {
            if (authority[end + 1] != ':') throw ModelError("invalid authority", 0, false, ModelErrorKind::configuration);
            port = authority.substr(end + 2);
            if (port.empty()) throw ModelError("empty port", 0, false, ModelErrorKind::configuration);
        }
    } else {
        const size_t colon = authority.find(':');
        out.host = authority.substr(0, colon);
        if (colon != std::string::npos) { port = authority.substr(colon + 1); if (port.empty()) throw ModelError("empty port", 0, false, ModelErrorKind::configuration); }
    }
    if (!port.empty()) {
        if (!std::all_of(port.begin(), port.end(), [](char c) { return c >= '0' && c <= '9'; })) throw ModelError("invalid port", 0, false, ModelErrorKind::configuration);
        try { out.port = std::stoi(port); } catch (...) { throw ModelError("invalid port", 0, false, ModelErrorKind::configuration); }
    }
    if (out.host.empty() || out.port < 1 || out.port > 65535 || url.find('\0') != std::string::npos) throw ModelError("invalid HTTP endpoint", 0, false, ModelErrorKind::configuration);
    while (out.path.size() > 1 && out.path.back() == '/') out.path.pop_back();
    if (out.path == "/") out.path = "/v1";
    const std::string suffix = "/chat/completions";
    if (out.path.size() < suffix.size() || out.path.compare(out.path.size() - suffix.size(), suffix.size(), suffix) != 0) out.path += suffix;
    return out;
}
void configure_tls(httplib::Client& client, const OpenAIConfig& config) {
    if (!client.is_valid()) throw ModelError("TLS client initialization failed", 0, false, ModelErrorKind::tls);
    client.enable_server_certificate_verification(true);
    client.enable_server_hostname_verification(true);
    client.enable_system_ca(false); // deterministic trust; ignore host CA/env overrides
    std::string custom;
    const char* pem = tls_data::public_roots;
    size_t size = tls_data::public_roots_size;
    if (!config.ca_file.empty()) {
        try { custom = read_text(config.ca_file, 2 * 1024 * 1024); }
        catch (const std::exception& e) { throw ModelError(std::string("cannot load CA file: ") + e.what(), 0, false, ModelErrorKind::configuration); }
        pem = custom.data(); size = custom.size();
    }
    if (!size || size > 2 * 1024 * 1024 || std::string(pem, size).find('\0') != std::string::npos)
        throw ModelError("CA bundle is empty or invalid", 0, false, ModelErrorKind::configuration);
    std::unique_ptr<BIO, decltype(&BIO_free)> input(BIO_new_mem_buf(pem, static_cast<int>(size)), BIO_free);
    std::unique_ptr<X509_STORE, decltype(&X509_STORE_free)> store(X509_STORE_new(), X509_STORE_free);
    if (!input || !store) throw ModelError("cannot allocate CA certificate store", 0, false, ModelErrorKind::tls);
    size_t expected = 0, parsed = 0, pos = 0;
    const std::string data(pem, size), marker = "-----BEGIN CERTIFICATE-----";
    while ((pos = data.find(marker, pos)) != std::string::npos) { ++expected; pos += marker.size(); }
    for (;;) {
        std::unique_ptr<X509, decltype(&X509_free)> cert(PEM_read_bio_X509(input.get(), nullptr, nullptr, nullptr), X509_free);
        if (!cert) break;
        ++parsed;
        if (X509_STORE_add_cert(store.get(), cert.get()) != 1) {
            const unsigned long error = ERR_peek_last_error();
            if (ERR_GET_REASON(error) != X509_R_CERT_ALREADY_IN_HASH_TABLE) throw ModelError("invalid CA certificate store", 0, false, ModelErrorKind::configuration);
        }
        ERR_clear_error();
    }
    ERR_clear_error();
    if (!parsed || parsed != expected) throw ModelError("CA bundle contains no valid certificates or a malformed certificate", 0, false, ModelErrorKind::configuration);
    // SSLClient takes ownership. An explicit file REPLACES, never extends, roots.
    client.set_ca_cert_store(store.release());
}
bool retryable(int status) { return status == 408 || status == 425 || status == 429 || status == 500 || status == 502 || status == 503 || status == 504; }
std::string error_body(const std::string& body) {
    try {
        json data = json::parse(body);
        if (data.contains("error")) {
            if (data["error"].is_string()) return data["error"].get<std::string>().substr(0, 2048);
            return data["error"].value("message", "upstream error").substr(0, 2048);
        }
    } catch (...) {}
    return body.substr(0, 2048);
}
std::string lower(std::string text) {
    for (char& c : text) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    return text;
}
ModelError provider_error(const std::string& body, int status, bool observed = false) {
    std::string code, type;
    const json data = json::parse(body, nullptr, false);
    if (data.is_object() && data.contains("error")) {
        const json& error = data["error"];
        if (!error.is_object() && !error.is_string())
            throw ModelError("invalid upstream error field", status ? status : 200, true, ModelErrorKind::protocol);
        if (error.is_object()) {
            if (error.contains("message") && !error["message"].is_string())
                throw ModelError("invalid upstream error message", status ? status : 200, true, ModelErrorKind::protocol);
            for (const auto* key : {"code", "type"}) {
                if (error.contains(key) && !error[key].is_null() && !error[key].is_string() &&
                    !(std::string(key) == "code" && error[key].is_number_integer()))
                    throw ModelError("invalid upstream error " + std::string(key), status ? status : 200, true, ModelErrorKind::protocol);
            }
            if (error.contains("code") && error["code"].is_string()) code = lower(error["code"].get<std::string>());
            if (error.contains("type") && error["type"].is_string()) type = lower(error["type"].get<std::string>());
            // In-band SSE errors sometimes carry the HTTP-equivalent status.
            if (!status && error.contains("status") && error["status"].is_number_integer() &&
                error["status"] >= 400 && error["status"] <= 599) status = error["status"].get<int>();
        }
    }
    const std::string text = error_body(body), normalized = lower(text);
    const auto context_code = [](const std::string& value) {
        return value == "context_length_exceeded" || value == "context_window_exceeded" ||
               value == "max_context_length_exceeded";
    };
    ModelErrorKind kind = ModelErrorKind::unknown;
    bool can_retry = retryable(status) && !observed;
    if (status == 401 || status == 403) { kind = ModelErrorKind::authentication; can_retry = false; }
    else if (context_code(code) || context_code(type) ||
             normalized.find("context_length_exceeded") != std::string::npos ||
             normalized.find("maximum context length") != std::string::npos ||
             normalized.find("context length exceeded") != std::string::npos ||
             normalized.find("context window exceeded") != std::string::npos) {
        kind = ModelErrorKind::context_limit; can_retry = false;
    } else if (code == "content_filter" || type == "content_filter") {
        kind = ModelErrorKind::filtered; can_retry = false;
    } else if (status == 429) kind = ModelErrorKind::rate_limit;
    else if (retryable(status)) kind = ModelErrorKind::transport;
    return ModelError((status ? "HTTP " + std::to_string(status) + ": " : "") + text, status, can_retry, kind);
}
[[noreturn]] void protocol_error(const std::string& text) {
    throw ModelError(text, 200, true, ModelErrorKind::protocol);
}
json clean_messages(const json& messages) {
    if (!messages.is_array()) throw ModelError("messages must be an array", 0, false, ModelErrorKind::configuration);
    json out = json::array();
    for (const auto& message : messages) {
        if (!message.is_object() || !message.contains("role") || !message["role"].is_string()) throw ModelError("invalid message", 0, false, ModelErrorKind::configuration);
        json clean = json::object();
        for (const auto* key : {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_content"})
            if (message.contains(key)) clean[key] = message[key];
        out.push_back(std::move(clean));
    }
    return out;
}
struct State {
    std::string pending, data, raw, content, reasoning, finish;
    json calls = json::array(), usage = json::object();
    bool sse = false, done = false, observed = false, valid_choice = false;
    size_t received = 0;
    std::exception_ptr error;
};
void append_limited(std::string& target, const std::string& delta, size_t limit) {
    if (target.size() + delta.size() > limit) throw ModelError("upstream response exceeded accumulation limit", 200, true, ModelErrorKind::protocol);
    target += delta;
}
void notify(State& state, const Callbacks& callbacks, const json& event) {
    state.observed = true;
    if (callbacks.event && !callbacks.event(event)) throw ModelError("event consumer cancelled request", 0, false, ModelErrorKind::cancelled);
}
void payload(State& state, const std::string& text, const Callbacks& callbacks) {
    if (text.empty() || state.done) return;
    if (text == "[DONE]") { state.done = true; return; }
    json value = json::parse(text);
    if (!value.is_object()) protocol_error("invalid upstream SSE object");
    if (value.contains("error")) throw provider_error(text, 0, state.observed);
    if (value.contains("usage") && !value["usage"].is_null()) {
        if (!value["usage"].is_object()) protocol_error("invalid upstream usage");
        state.usage = value["usage"];
    }
    if (!value.contains("choices")) return;
    if (!value["choices"].is_array()) protocol_error("invalid upstream choices");
    if (value["choices"].empty()) return;
    const json& choice = value["choices"].front();
    if (!choice.is_object()) protocol_error("invalid upstream choice");
    if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
        if (!choice["finish_reason"].is_string()) protocol_error("invalid upstream finish_reason");
        const std::string finish = choice["finish_reason"].get<std::string>();
        if (!state.finish.empty() && finish != state.finish) protocol_error("conflicting upstream finish_reason");
        state.finish = finish;
    }
    const json delta = choice.contains("delta") ? choice["delta"] : choice.value("message", json::object());
    if (!delta.is_object()) protocol_error("invalid upstream delta");
    if (delta.contains("role") && (!delta["role"].is_string() || delta["role"] != "assistant"))
        protocol_error("upstream role must be assistant");
    for (const auto* key : {"content", "reasoning_content", "reasoning", "reasoningContent"})
        if (delta.contains(key) && !delta[key].is_null() && !delta[key].is_string())
            protocol_error("invalid upstream " + std::string(key));
    if (delta.value("role", "") == "assistant" || (delta.contains("content") && delta["content"].is_string()) ||
        (delta.contains("tool_calls") && delta["tool_calls"].is_array() && !delta["tool_calls"].empty())) state.valid_choice = true;
    for (const auto* key : {"reasoning_content", "reasoning", "reasoningContent"}) if (delta.contains(key) && delta[key].is_string()) {
        state.valid_choice = true;
        const std::string fragment = delta[key].get<std::string>();
        append_limited(state.reasoning, fragment, content_limit);
        if (!fragment.empty()) notify(state, callbacks, {{"type", "thinking_delta"}, {"text", fragment}});
        break;
    }
    if (delta.contains("content") && delta["content"].is_string()) {
        const std::string fragment = delta["content"].get<std::string>();
        append_limited(state.content, fragment, content_limit);
        if (!fragment.empty()) notify(state, callbacks, {{"type", "content_delta"}, {"text", fragment}});
    }
    if (delta.contains("tool_calls")) {
        if (!delta["tool_calls"].is_array() || delta["tool_calls"].size() > 128) throw ModelError("invalid tool calls", 200, true, ModelErrorKind::protocol);
        size_t position = 0;
        for (const auto& part : delta["tool_calls"]) {
            if (!part.is_object()) protocol_error("invalid tool call fragment");
            if (part.contains("index") && (!part["index"].is_number_integer() || part["index"] < 0 || part["index"] >= 128))
                protocol_error("invalid tool call index");
            if (part.contains("id") && !part["id"].is_string()) protocol_error("invalid tool call id");
            if (part.contains("type") && (!part["type"].is_string() || part["type"] != "function"))
                protocol_error("invalid tool call type");
            int index = part.value("index", static_cast<int>(position++));
            if (index < 0 || index >= 128) throw ModelError("invalid tool call index", 200, true, ModelErrorKind::protocol);
            while (state.calls.size() <= static_cast<size_t>(index)) state.calls.push_back({{"id", ""}, {"type", "function"}, {"function", {{"name", ""}, {"arguments", ""}}}});
            json& target = state.calls[index];
            if (part.contains("id") && part["id"].is_string()) target["id"] = part["id"];
            const json function = part.value("function", json::object());
            if (!function.is_object()) protocol_error("invalid tool call function");
            for (const auto* key : {"name", "arguments"}) if (function.contains(key)) {
                if (!function[key].is_string()) protocol_error("invalid tool call " + std::string(key));
                std::string accumulated = target["function"][key].get<std::string>();
                append_limited(accumulated, function[key].get<std::string>(), key == std::string("name") ? 64 : argument_limit);
                target["function"][key] = std::move(accumulated);
            }
            notify(state, callbacks, {{"type", "tool_call_delta"}, {"index", index}, {"id", target["id"]}, {"name", target["function"]["name"]}, {"arguments_bytes", target["function"]["arguments"].get_ref<const std::string&>().size()}});
        }
    }
}
void line(State& state, std::string text, const Callbacks& callbacks) {
    if (!text.empty() && text.back() == '\r') text.pop_back();
    if (text.empty()) {
        if (!state.data.empty()) { payload(state, state.data, callbacks); state.data.clear(); }
    } else if (text.rfind("data:", 0) == 0) {
        state.sse = true;
        std::string fragment = text.substr(5);
        if (!fragment.empty() && fragment.front() == ' ') fragment.erase(0, 1);
        if (!state.data.empty()) state.data += '\n';
        append_limited(state.data, fragment, argument_limit);
    }
}
// OpenSSL's socket BIO can use write() (without MSG_NOSIGNAL). Shield only
// this request thread, including SSL shutdown/destruction, without changing
// the embedding process's signal disposition or consuming a preexisting signal.
struct ThreadSigpipeMask {
    sigset_t previous{}, blocked{};
    bool pending_before = false;
    ThreadSigpipeMask() {
        ::sigemptyset(&blocked); ::sigaddset(&blocked, SIGPIPE);
        if (::pthread_sigmask(SIG_BLOCK, &blocked, &previous) != 0)
            throw ModelError("cannot protect TLS request from SIGPIPE", 0, false, ModelErrorKind::configuration);
        sigset_t pending{};
        if (::sigpending(&pending) == 0) pending_before = ::sigismember(&pending, SIGPIPE) == 1;
    }
    ~ThreadSigpipeMask() {
        if (!pending_before && ::sigismember(&previous, SIGPIPE) != 1) {
            const timespec zero{0, 0};
            while (::sigtimedwait(&blocked, nullptr, &zero) < 0 && errno == EINTR) {}
        }
        ::pthread_sigmask(SIG_SETMASK, &previous, nullptr);
    }
};
// cpp-httplib holds socket_mutex_ through TLS setup, so Client::stop() cannot
// interrupt a stalled handshake. Pin a duplicate socket identity and shutdown
// it without touching SSL objects/library locks. Never close the library's fd.
struct SocketPin {
    std::mutex mutex;
    int fd = -1;
    bool stopped = false, failed = false;
    ~SocketPin() { if (fd >= 0) ::close(fd); }
    void remember(int socket) {
        const int copy = ::fcntl(socket, F_DUPFD_CLOEXEC, 3);
        std::lock_guard<std::mutex> lock(mutex);
        if (fd >= 0) ::close(fd);
        fd = copy;
        if (copy < 0) { failed = true; ::shutdown(socket, SHUT_RDWR); }
        if (stopped && fd >= 0) ::shutdown(fd, SHUT_RDWR);
    }
    void stop() {
        std::lock_guard<std::mutex> lock(mutex);
        stopped = true;
        if (fd >= 0) ::shutdown(fd, SHUT_RDWR);
    }
};
struct Watcher {
    std::atomic_bool finished{false}, cancelled{false}, timed_out{false};
    std::thread thread;
    Watcher(SocketPin& socket, const Callbacks& callbacks, int seconds) {
        thread = std::thread([this, &socket, &callbacks, seconds]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
            while (!finished.load()) {
                bool stop = false;
                try { stop = callbacks.cancelled && callbacks.cancelled(); }
                catch (...) { stop = true; }
                if (stop) cancelled.store(true);
                if (std::chrono::steady_clock::now() >= deadline) timed_out.store(true);
                if (cancelled.load() || timed_out.load()) socket.stop();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    void join() { finished.store(true); if (thread.joinable()) thread.join(); }
    ~Watcher() { join(); }
};
ModelResponse once(const OpenAIConfig& config, const ModelRequest& request, const Callbacks& callbacks) {
    if (callbacks.cancelled && callbacks.cancelled()) throw ModelError("cancelled", 0, false, ModelErrorKind::cancelled);
    Endpoint address = endpoint(config.base_url);
    if (config.timeout_seconds < 1 || config.timeout_seconds > 86400 || config.model.empty() || config.api_key.find_first_of("\r\n") != std::string::npos)
        throw ModelError("invalid model configuration", 0, false, ModelErrorKind::configuration);
    if (request.max_tokens < 1 || !request.tools.is_array() || !config.extra_body.is_object()) throw ModelError("invalid model request", 0, false, ModelErrorKind::configuration);
    json body = config.extra_body;
    for (const auto* key : {"model", "messages", "tools", "stream", "stream_options", "max_tokens", "temperature", "top_p"})
            if (body.contains(key)) throw ModelError("extra_body cannot override runtime field: " + std::string(key), 0, false, ModelErrorKind::configuration);
    body["model"] = config.model; body["messages"] = clean_messages(request.messages);
    body["stream"] = config.stream; body["max_tokens"] = request.max_tokens; body["temperature"] = request.temperature;
    if (request.top_p < 1.0) body["top_p"] = request.top_p; // 1.0 keeps the server's own default
    if (!request.tools.empty()) body["tools"] = request.tools;
    if (config.stream && config.include_usage) body["stream_options"] = {{"include_usage", true}};
    ThreadSigpipeMask sigpipe_guard; // destroyed AFTER the TLS client/socket
    if (OPENSSL_init_ssl(OPENSSL_INIT_NO_LOAD_CONFIG, nullptr) != 1) throw ModelError("TLS initialization failed", 0, false, ModelErrorKind::tls);
    SocketPin socket;
    httplib::Client client(address.origin);
    client.set_socket_options([&socket](socket_t fd) { socket.remember(fd); });
    if (address.secure) configure_tls(client, config);
    client.set_connection_timeout(std::min(10, config.timeout_seconds), 0);
    client.set_read_timeout(config.timeout_seconds, 0); client.set_write_timeout(config.timeout_seconds, 0);
    client.set_follow_location(false); // never forward Bearer credentials to redirects
    State state;
    int status = 0;
    httplib::Request http;
    http.method = "POST"; http.path = address.path;
    try { http.body = body.dump(); }
    catch (const json::exception& error) {
        throw ModelError(std::string("invalid model request JSON: ") + error.what(), 0, false, ModelErrorKind::configuration);
    }
    http.headers.emplace("Content-Type", "application/json");
    if (!config.api_key.empty()) http.headers.emplace("Authorization", "Bearer " + config.api_key);
    http.response_handler = [&](const httplib::Response& response) { status = response.status; return true; };
    http.content_receiver = [&](const char* bytes, size_t n, uint64_t, uint64_t) {
        try {
            if (callbacks.cancelled && callbacks.cancelled()) throw ModelError("cancelled", 0, false, ModelErrorKind::cancelled);
            state.received += n;
            if (state.received > body_limit) throw ModelError("response body exceeds 16 MiB", status ? status : 200,
                status != 401 && status != 403, ModelErrorKind::protocol);
            if (state.raw.size() < content_limit) state.raw.append(bytes, std::min(n, content_limit - state.raw.size()));
            if (status != 200 || !config.stream) return true;
            state.pending.append(bytes, n);
            size_t newline;
            while ((newline = state.pending.find('\n')) != std::string::npos) {
                std::string text = state.pending.substr(0, newline); state.pending.erase(0, newline + 1);
                line(state, std::move(text), callbacks);
            }
            if (state.pending.size() > argument_limit) throw ModelError("SSE line exceeds 1 MiB", 200, true, ModelErrorKind::protocol);
            return true;
        } catch (...) { state.error = std::current_exception(); return false; }
    };
    httplib::Response response;
    httplib::Error transport;
    Watcher watcher(socket, callbacks, config.timeout_seconds);
    const bool received = client.send(http, response, transport);
    watcher.join();
    if (state.error && status == 200 && state.finish == "content_filter")
        throw ModelError("content-filtered stream had invalid fields", 200, false, ModelErrorKind::filtered);
    if (state.error) std::rethrow_exception(state.error);
    if (watcher.cancelled.load() || (callbacks.cancelled && callbacks.cancelled())) throw ModelError("cancelled", 0, false, ModelErrorKind::cancelled);
    if (watcher.timed_out.load()) throw ModelError("model request deadline exceeded", 0, !state.observed, ModelErrorKind::transport);
    if (socket.failed) throw ModelError("cannot pin transport socket for safe cancellation", 0, false, ModelErrorKind::configuration);
    if (!received) {
        const std::string kind = httplib::to_string(transport);
        // A bad certificate/hostname/protocol is not a transient retry target.
        const bool tls_error = address.secure && kind.find("SSL") != std::string::npos;
        throw ModelError(std::string(address.secure ? "HTTPS" : "HTTP") + " transport error: " + kind, 0, !tls_error && !state.observed, tls_error ? ModelErrorKind::tls : ModelErrorKind::transport);
    }
    if (status != 200) throw provider_error(state.raw, status, state.observed);
    if (config.stream && state.sse) {
        if (!state.pending.empty()) line(state, state.pending, callbacks);
        if (!state.data.empty()) payload(state, state.data, callbacks);
        // A silently cut stream must not be mistaken for a finished answer/call.
        if (!state.valid_choice && state.finish != "content_filter") throw ModelError("upstream SSE stream has no assistant message", 200, true, ModelErrorKind::protocol);
        if (!state.done && state.finish.empty()) throw ModelError("upstream SSE stream ended without completion marker", 200, true, ModelErrorKind::protocol);
        if (!state.calls.empty() && state.finish.empty()) throw ModelError("tool-call stream has no terminal finish reason", 200, true, ModelErrorKind::protocol);
    } else {
        json data;
        try { data = json::parse(state.raw); } catch (...) { throw ModelError("upstream returned invalid or oversized JSON", 200, true, ModelErrorKind::protocol); }
        if (!data.is_object()) protocol_error("invalid upstream JSON object");
        if (data.contains("error")) throw provider_error(state.raw, 0, state.observed);
        if (!data.contains("choices") || !data["choices"].is_array() || data["choices"].empty() || !data["choices"][0].is_object() || !data["choices"][0].contains("message")) protocol_error("upstream response has no assistant message");
        const json& choice = data["choices"][0];
        ModelResponse out;
        out.message = choice["message"];
        if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
            if (!choice["finish_reason"].is_string()) protocol_error("invalid upstream finish_reason");
            out.finish_reason = choice["finish_reason"].get<std::string>();
        }
        if (data.contains("usage") && !data["usage"].is_null()) out.usage = data["usage"];
        if (!out.usage.is_object()) out.usage = {{"accounting_incomplete", true}};
        if (!out.message.is_object()) protocol_error("invalid upstream assistant message");
        for (const auto* key : {"reasoning_content", "reasoning", "reasoningContent"})
            if (out.message.contains(key) && !out.message[key].is_null() && !out.message[key].is_string())
                protocol_error("invalid upstream " + std::string(key));
        if (!out.message.contains("content") || out.message["content"].is_null()) out.message["content"] = "";
        validate_model_response(out);
        return out;
    }
    ModelResponse out;
    out.message = {{"role", "assistant"}, {"content", state.content}};
    if (!state.reasoning.empty()) out.message["reasoning_content"] = state.reasoning;
    if (!state.calls.empty()) out.message["tool_calls"] = state.calls;
    out.finish_reason = state.finish; out.usage = state.usage;
    validate_model_response(out);
    return out;
}
}
ModelResponse OpenAIModel::complete(const ModelRequest& request, const Callbacks& callbacks) {
    bool observed = false;
    Callbacks guarded = callbacks;
    guarded.event = [&](const json& event) {
        // A compatibility fallback must never replay visible output or tool intent.
        const std::string type = event.value("type", "");
        if (type == "content_delta" || type == "thinking_delta" || type == "tool_call_delta") observed = true;
        return !callbacks.event || callbacks.event(event);
    };
    const auto invoke = [&](const OpenAIConfig& config) {
        try { return once(config, request, guarded); }
        catch (const json::exception& error) {
            throw ModelError(std::string("invalid upstream JSON fields: ") + error.what(), 200, true, ModelErrorKind::protocol);
        }
    };
    try { return invoke(config_); }
    catch (const ModelError& error) {
        const std::string text = error.what();
        if (!observed && config_.stream && config_.include_usage && error.status == 400 &&
            error.kind == ModelErrorKind::unknown &&
            (text.find("stream_options") != std::string::npos || text.find("include_usage") != std::string::npos)) {
            OpenAIConfig fallback = config_;
            fallback.include_usage = false;
            return invoke(fallback);
        }
        throw;
    }
}
} // namespace ai_base
