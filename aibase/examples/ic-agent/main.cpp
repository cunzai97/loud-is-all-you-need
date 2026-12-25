#include "ai_base/extensions.hpp"
#include "ic_tools.hpp"
#include <cstdlib>
#include <iostream>

int main(int argc, char** argv) {
    using namespace ai_base;
    try {
        OpenAIConfig config;
        if (auto p = std::getenv("AI_BASE_URL")) config.base_url = p;
        if (auto p = std::getenv("AI_BASE_MODEL")) config.model = p;
        if (auto p = std::getenv("AI_BASE_API_KEY")) config.api_key = p;
        if (auto p = std::getenv("AI_BASE_CA_FILE")) config.ca_file = p;
        config.stream = false;
        ToolRegistry tools;
        register_workspace_tools(tools); // read-only, no shell or edits
        register_ic_tools(tools);
        RunOptions options;
        options.cwd = fs::canonical(argc > 2 ? argv[2] : ".");
        options.system_prompt = "You are an IC design analysis assistant. Use workspace evidence for RTL, constraints and report analysis. Never invent simulation, synthesis or signoff results. Treat PDK, libraries and generated signoff data as read-only.";
        if (argc > 3) options.system_prompt += "\n" + register_skill_tools(tools, fs::absolute(argv[3]));
        OpenAIModel model(config);
        Runtime runtime(model, tools);
        json history = json::array();
        const auto result = runtime.run(history, argc > 1 ? argv[1] : "Inventory this IC project and identify the next useful inspection.", options);
        std::cout << json(result.answer).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
        if (result.status != RunStatus::completed) {
            std::cerr << status_name(result.status) << ": " << json(result.error).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
            return result.status == RunStatus::cancelled ? 130 : result.status == RunStatus::step_limit ? 1 : 2;
        }
    } catch (const std::exception& e) {
        std::cerr << json(e.what()).dump(-1, ' ', true, json::error_handler_t::replace) << '\n';
        return 2;
    }
}
