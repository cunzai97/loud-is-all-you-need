#include "ai_base/adapters.hpp"
#include <cstdlib>
#include <iostream>

// A single model call: no Runtime, agent loop, tools, sessions, or implicit files.
int main(int argc, char** argv) {
    using namespace ai_base;
    OpenAIConfig config;
    auto from_env = [](const char* name, std::string& target) {
        if (const char* value = std::getenv(name); value && *value) target = value;
    };
    from_env("AI_BASE_URL", config.base_url);
    from_env("AI_BASE_MODEL", config.model);
    from_env("AI_BASE_API_KEY", config.api_key);
    if (const char* value = std::getenv("AI_BASE_CA_FILE")) config.ca_file = value;
    config.stream = false;
    try {
        OpenAIModel model(config);
        ModelRequest request;
        request.messages = json::array({{{"role", "user"},
            {"content", argc > 1 ? argv[1] : "Say hello in one sentence."}}});
        ModelResponse response = complete_with_retry(model, request);
        // JSON-quote untrusted model text (including ANSI/C1 controls).
        std::cout << response.message.at("content").dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Model call failed: " << json(error.what()).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
        return 2;
    }
}
