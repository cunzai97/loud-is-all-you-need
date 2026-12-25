#include "ai_base/adapters.hpp"
#include <cstdlib>
#include <iostream>

// Explicit assembly of one deterministic, side-effect-free custom tool.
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
        ToolRegistry tools;
        Tool add;
        add.name = "add";
        add.description = "Add two integers between -1000000 and 1000000. No side effects.";
        json integer = {{"type", "integer"}, {"minimum", -1000000}, {"maximum", 1000000}};
        add.parameters = {{"type", "object"}, {"properties", {{"a", integer}, {"b", integer}}},
            {"required", json::array({"a", "b"})}, {"additionalProperties", false}};
        add.requires_approval = false;
        add.side_effects = false;
        add.execute = [](const json& arguments, const ToolContext&) -> ToolResult {
            auto sum = arguments.at("a").get<int64_t>() + arguments.at("b").get<int64_t>();
            return {json({{"sum", sum}}).dump(), false, 0};
        };
        tools.add(std::move(add));
        OpenAIModel model(config);
        Runtime runtime(model, tools);
        json messages = json::array();
        RunOptions options;
        options.max_steps = 4;
        options.system_prompt = "Use add for arithmetic and report its exact result.";
        RunResult result = runtime.run(messages, argc > 1 ? argv[1] : "Use add to calculate 19 + 23.", options);
        // JSON-quote untrusted model text (including ANSI/C1 controls).
        std::cout << json(result.answer).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
        if (result.status != RunStatus::completed) {
            std::cerr << status_name(result.status) << ": " << json(result.error).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
            return result.status == RunStatus::cancelled ? 130 : result.status == RunStatus::step_limit ? 1 : 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Custom tool example failed: " << json(error.what()).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
        return 2;
    }
}
