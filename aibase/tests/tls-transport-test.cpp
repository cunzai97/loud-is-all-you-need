// Direct SDK transport regression helper (not CLI: SIGPIPE must remain SIG_DFL).
/* Build separately against refreshed musl libraries, without changing build files:
 toolchain/bin/x86_64-linux-musl-g++ -O2 -std=c++17 -pthread -static \
   -ffunction-sections -fdata-sections -Wl,--gc-sections \
   -Iinclude -Ivendor/nlohmann tests/tls-transport-test.cpp \
   lib/libai_base_adapters.a lib/libai_base_http.a lib/libai_base_core.a \
   lib/libssl.a lib/libcrypto.a -ldl -o bin/tls-transport-test
*/
// Usage: tls-transport-test URL CA MODE (signal | cancel | normal).
// Fixtures/temporary CA and execution: python3 tests/https_smoke.py --bin-dir ./bin
#include "ai_base/adapters.hpp"
#include <chrono>
#include <csignal>
#include <iostream>
#include <pthread.h>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
sigset_t current_mask() {
    sigset_t mask{};
    require(::pthread_sigmask(SIG_BLOCK, nullptr, &mask) == 0, "cannot read signal mask");
    return mask;
}
bool pipe_pending() {
    sigset_t pending{};
    require(::sigpending(&pending) == 0, "cannot read pending signals");
    return ::sigismember(&pending, SIGPIPE) == 1;
}
void default_disposition() {
    struct sigaction disposition{};
    require(::sigaction(SIGPIPE, nullptr, &disposition) == 0, "cannot read SIGPIPE disposition");
    require(disposition.sa_handler == SIG_DFL, "SDK changed global SIGPIPE disposition");
}
void restored(const sigset_t& original) {
    default_disposition();
    const auto mask = current_mask();
    // Compare membership, not sigset_t padding/implementation-specific bytes.
    for (int number = 1; number < NSIG; ++number)
        require(::sigismember(&mask, number) == ::sigismember(&original, number),
                "SDK did not restore request thread's original signal mask");
    require(!pipe_pending(), "SDK leaked a pending SIGPIPE");
}
} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 4, "usage: tls-transport-test URL CA MODE (signal | cancel | normal)");
        const std::string mode = argv[3];
        require(mode == "signal" || mode == "cancel" || mode == "normal", "unknown mode");
        struct sigaction disposition{};
        disposition.sa_handler = SIG_DFL;
        require(::sigemptyset(&disposition.sa_mask) == 0, "cannot initialize disposition mask");
        require(::sigaction(SIGPIPE, &disposition, nullptr) == 0, "cannot set default SIGPIPE");
        require(!pipe_pending(), "unexpected pending SIGPIPE before SDK call");
        sigset_t pipe{};
        require(::sigemptyset(&pipe) == 0 && ::sigaddset(&pipe, SIGPIPE) == 0,
                "cannot initialize SIGPIPE mask");
        require(::pthread_sigmask(SIG_UNBLOCK, &pipe, nullptr) == 0, "cannot unblock SIGPIPE");
        const auto original = current_mask();
        require(::sigismember(&original, SIGPIPE) == 0, "SIGPIPE not initially unblocked");
        restored(original);

        ai_base::OpenAIConfig config;
        config.base_url = argv[1];
        config.ca_file = argv[2];
        config.model = "fake-https";
        config.api_key = "fake-https-key-never-real";
        config.timeout_seconds = 2;
        config.stream = mode == "signal";
        ai_base::OpenAIModel model(config);
        ai_base::ModelRequest request;
        request.messages = ai_base::json::array({{{"role", "user"}, {"content",
            mode == "cancel" ? std::string(4 * 1024 * 1024, 'x') : "HTTPS SDK contract"}}});
        ai_base::Callbacks callbacks;
        bool injected = false;
        const auto request_thread = ::pthread_self();
        if (mode == "signal") {
            callbacks.event = [&](const ai_base::json& event) {
                if (event.value("type", "") != "content_delta" || injected) return true;
                require(::pthread_equal(::pthread_self(), request_thread) != 0,
                        "content callback not on requesting thread");
                default_disposition();
                const auto mask = current_mask();
                require(::sigismember(&mask, SIGPIPE) == 1, "SIGPIPE not blocked in TLS callback");
                require(::raise(SIGPIPE) == 0, "cannot inject SIGPIPE");
                require(pipe_pending(), "injected SIGPIPE not pending");
                injected = true;
                return false;
            };
        }
        const auto start = std::chrono::steady_clock::now();
        if (mode == "cancel") {
            // May be polled concurrently by the watcher; immutable start is safe.
            callbacks.cancelled = [start] {
                return std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(200);
            };
        }
        ai_base::ModelResponse response;
        std::string error;
        bool failed = false;
        try {
            response = model.complete(request, callbacks);
        } catch (const ai_base::ModelError& exception) {
            failed = true;
            error = exception.what();
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        // complete() has returned/unwound: transport and TLS shutdown must be done.
        restored(original);
        if (mode == "signal") {
            require(injected, "no content_delta reached SIGPIPE injection");
            require(failed && error == "event consumer cancelled request",
                    "event cancellation did not surface as the expected SDK error");
            std::cout << "SIGPIPE_GUARD_OK\n" << std::flush;
            // A library-wide SIG_IGN or a leaked blocked mask would survive this.
            ::raise(SIGPIPE);
            throw std::runtime_error("default SIGPIPE did not terminate helper");
        }
        if (mode == "cancel") {
            require(failed && error == "cancelled", "SDK did not report callback cancellation");
            require(elapsed >= std::chrono::milliseconds(200) && elapsed < std::chrono::seconds(3),
                    "SDK cancellation outside expected 200ms..3s window");
            std::cout << "SDK_CANCELLED\n" << std::flush;
        } else {
            require(!failed, "normal SDK completion failed");
            require(response.message.value("content", "") == "HTTPS 中文" && response.finish_reason == "stop",
                    "normal SDK completion returned wrong answer");
            std::cout << "SDK_NORMAL_OK\n" << std::flush;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "TLS SDK regression failed: " << error.what() << '\n';
        return 2;
    }
}
