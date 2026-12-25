#include "ic_tools.hpp"
#include "ai_base/adapters.hpp"
#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <sstream>

namespace ai_base {
namespace {
// Extracted IC algorithms from ic-design-agent-offline; no model/session dependencies.
using tool_output_callback = std::function<void(const std::string&)>;
constexpr size_t TOOL_STREAM_CHUNK = 2048;
static void emit_tool_text(const tool_output_callback& callback, const std::string& text) {
    if (callback) callback(text);
}
static std::string truncate_output(const std::string& text) {
    return text.size() <= 64 * 1024 ? text : text.substr(0, 64 * 1024 - 40) + "\n[IC output truncated]\n";
}
static std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : static_cast<char>(ch);
    });
    return value;
}

static std::string relative_display(const fs::path & root, const fs::path & path) {
    const fs::path relative = path.lexically_relative(fs::absolute(root).lexically_normal());
    return relative.empty() ? path.string() : relative.string();
}

static bool hidden_relative_path(const fs::path & relative) {
    for (const fs::path & part : relative) {
        const std::string name = part.string();
        if (name.size() > 1 && name.front() == '.') {
            return true;
        }
    }
    return false;
}

static std::vector<fs::path> collect_regular_files(const fs::path & root, const fs::path & start, size_t limit,
                                                   const tool_output_callback & on_progress = {}) {
    std::vector<fs::path> result;
    std::error_code ec;
    // Best-effort metadata scan only; every content read uses fd-relative I/O.
    if (fs::is_regular_file(fs::symlink_status(start))) {
        result.push_back(start);
        return result;
    }
    for (fs::recursive_directory_iterator iterator(start, fs::directory_options::skip_permission_denied, ec), end; !ec && iterator != end && result.size() < limit; iterator.increment(ec)) {
        emit_tool_text(on_progress, "");
        const auto relative = iterator->path().lexically_relative(fs::absolute(root).lexically_normal());
        if (iterator->is_symlink(ec) || hidden_relative_path(relative)) {
            iterator.disable_recursion_pending();
            continue;
        }
        if (iterator->is_regular_file(ec)) {
            if (!ec) {
                result.push_back(workspace_path(root, iterator->path().string()));
                if (result.size() % 500 == 0) {
                    emit_tool_text(on_progress, "[scan] " + std::to_string(result.size()) + " files discovered\n");
                }
            }
        }
        ec.clear();
    }
    if (ec) throw std::runtime_error("cannot scan IC project: " + ec.message());
    std::sort(result.begin(), result.end());
    return result;
}

static std::string trim_left(std::string value) {
    const size_t first = value.find_first_not_of(" \t\r");
    return first == std::string::npos ? "" : value.substr(first);
}

static std::string identifier_after(const std::string & line, const std::string & keyword) {
    std::string value = trim_left(line);
    if (lower_ascii(value.substr(0, keyword.size())) != keyword || (value.size() > keyword.size() && (std::isalnum(static_cast<unsigned char>(value[keyword.size()])) || value[keyword.size()] == '_' || value[keyword.size()] == '$'))) {
        return "";
    }
    value = trim_left(value.substr(keyword.size()));
    size_t end = 0;
    while (end < value.size()) {
        const unsigned char ch = static_cast<unsigned char>(value[end]);
        if (!(std::isalnum(ch) || ch == '_' || ch == '$' || ch == '\\')) {
            break;
        }
        ++end;
    }
    // Keep hostile single-line declarations from exploding inventory memory.
    return value.substr(0, std::min<size_t>(end, 512));
}

static bool hdl_extension(const fs::path & path) {
    static const std::set<std::string> extensions = {".v", ".sv", ".vh", ".svh", ".vhd", ".vhdl"};
    return extensions.count(lower_ascii(path.extension().string())) != 0;
}

static std::string hdl_outline_tool(const fs::path & root, const json & args, const tool_output_callback & on_output) {
    if (!args.contains("path") || !args["path"].is_string()) {
        throw std::runtime_error("hdl_outline requires string path");
    }
    const fs::path path = workspace_path(root, args["path"].get<std::string>());
    if (!hdl_extension(path)) {
        throw std::runtime_error("hdl_outline supports .v, .sv, .vh, .svh, .vhd and .vhdl files");
    }
    std::istringstream input(read_workspace_text(root, path.string(), 8 * 1024 * 1024));
    static const std::vector<std::string> keywords = {"module", "interface", "package", "program", "class", "checker", "primitive", "function", "task", "entity", "architecture"};
    std::ostringstream output;
    std::string pending;
    std::string line;
    int line_number = 0;
    int matches = 0;
    while (std::getline(input, line) && line_number < 500000 && matches < 500) {
        emit_tool_text(on_output, "");
        ++line_number;
        const std::string trimmed = trim_left(line);
        if (trimmed.compare(0, 2, "//") == 0 || trimmed.compare(0, 2, "--") == 0) {
            continue;
        }
        for (const std::string & keyword : keywords) {
            const std::string identifier = identifier_after(trimmed, keyword);
            if (!identifier.empty()) {
                if (keyword == "function" || keyword == "task") {
                    const std::string rendered = std::to_string(line_number) + ": " + trimmed.substr(0, 500) + '\n';
                    output << rendered;
                    pending += rendered;
                } else {
                    const std::string rendered = std::to_string(line_number) + ": " + keyword + ' ' + identifier + '\n';
                    output << rendered;
                    pending += rendered;
                }
                ++matches;
                if (pending.size() >= TOOL_STREAM_CHUNK) {
                    emit_tool_text(on_output, pending);
                    pending.clear();
                }
                break;
            }
        }
        if (trimmed.compare(0, 8, "`include") == 0 || trimmed.compare(0, 6, "import") == 0) {
            const std::string rendered = std::to_string(line_number) + ": " + trimmed + '\n';
            output << rendered;
            pending += rendered;
            ++matches;
            if (pending.size() >= TOOL_STREAM_CHUNK) {
                emit_tool_text(on_output, pending);
                pending.clear();
            }
        }
    }
    const std::string result = matches == 0 ? "(no HDL declarations found)" : truncate_output(output.str());
    if (matches == 0) emit_tool_text(on_output, result);
    else emit_tool_text(on_output, pending);
    return result;
}

static std::string ic_project_summary_tool(const fs::path & root, const json & args, const tool_output_callback & on_output) {
    const fs::path start = workspace_path(root, args.value("path", "."));
    const int max_files = args.value("max_files", 10000);
    if (max_files < 1 || max_files > 50000) {
        throw std::runtime_error("max_files must be 1..50000");
    }
    std::map<std::string, size_t> counts;
    std::map<std::string, std::vector<std::string>> samples;
    std::vector<std::string> units;
    emit_tool_text(on_output, "[inventory] collecting project files\n");
    size_t processed = 0;
    for (const fs::path & path : collect_regular_files(root, start, static_cast<size_t>(max_files), on_output)) {
        emit_tool_text(on_output, "");
        ++processed;
        const std::string extension = lower_ascii(path.extension().string());
        const std::string filename = lower_ascii(path.filename().string());
        const std::string display = relative_display(root, path);
        std::string category = "other";
        if (hdl_extension(path)) category = "rtl_hdl";
        if (extension == ".sdc" || extension == ".xdc" || extension == ".upf" || extension == ".cpf") category = "constraints_power_intent";
        if (extension == ".tcl" || extension == ".do" || extension == ".sh" || extension == ".py" || extension == ".mk" || filename == "makefile") category = "flow_scripts";
        if (extension == ".rpt" || extension == ".report" || extension == ".log" || extension == ".summary") category = "reports_logs";
        if (extension == ".lib" || extension == ".db" || extension == ".lef" || extension == ".def" || extension == ".gds" || extension == ".gds2" || extension == ".spef" || extension == ".sdf") category = "implementation_data";
        if (extension == ".vcd" || extension == ".fsdb" || extension == ".wlf" || extension == ".saif") category = "waveforms_activity";
        if (display.find("netlist") != std::string::npos || extension == ".vg" || extension == ".edf" || extension == ".edif" || extension == ".ddc") category = "netlists";
        ++counts[category];
        if (samples[category].size() < 12) {
            samples[category].push_back(display);
        }
        if (category == "rtl_hdl" && units.size() < 200) {
            if (fs::file_size(path) > 8 * 1024 * 1024) continue;
            std::istringstream input(read_workspace_text(root, path.string(), 8 * 1024 * 1024));
            std::string line;
            int line_number = 0;
            while (input && std::getline(input, line) && line_number++ < 200000 && units.size() < 200) {
                emit_tool_text(on_output, "");
                for (const std::string keyword : {"module", "interface", "package", "entity"}) {
                    const std::string identifier = identifier_after(line, keyword);
                    if (!identifier.empty()) {
                        units.push_back(keyword + " " + identifier + " @ " + display + ':' + std::to_string(line_number));
                        break;
                    }
                }
            }
        }
        if (processed % 500 == 0) {
            emit_tool_text(on_output, "[inventory] analyzed " + std::to_string(processed) + " files\n");
        }
    }
    json result = {{"root", start.string()}, {"counts", counts}, {"samples", samples}, {"design_units", units},
                   {"file_limit_reached", processed == static_cast<size_t>(max_files)}};
    const std::string rendered = truncate_output(result.dump(2));
    emit_tool_text(on_output, rendered);
    return rendered;
}

static std::string report_metrics_tool(const fs::path & root, const json & args, const tool_output_callback & on_output) {
    if (!args.contains("path") || !args["path"].is_string()) {
        throw std::runtime_error("report_metrics requires string path");
    }
    const fs::path path = workspace_path(root, args["path"].get<std::string>());
    const int max_matches = args.value("max_matches", 300);
    if (max_matches < 1 || max_matches > 2000) {
        throw std::runtime_error("max_matches must be 1..2000");
    }
    std::vector<std::string> keywords = {"wns", "tns", "slack", "arrival time", "required time", "clock period", "critical path", "cell area", "total area", "leakage power", "dynamic power", "total power", "congestion", "overflow", "drc", "lvs", "violation", "unconstrained", "error", "fatal", "failed", "passed"};
    if (args.contains("keywords")) {
        if (!args["keywords"].is_array() || args["keywords"].empty() || args["keywords"].size() > 64) {
            throw std::runtime_error("keywords must be an array of 1..64 strings");
        }
        keywords.clear();
        for (const json & item : args["keywords"]) {
            keywords.push_back(lower_ascii(item.get<std::string>()));
        }
    }
    std::istringstream input(read_workspace_text(root, path.string(), 8 * 1024 * 1024));
    std::ostringstream output;
    std::string pending;
    std::string line;
    int line_number = 0;
    int matches = 0;
    while (std::getline(input, line) && line_number < 2000000 && matches < max_matches) {
        emit_tool_text(on_output, "");
        ++line_number;
        const std::string lowered = lower_ascii(line);
        if (std::any_of(keywords.begin(), keywords.end(), [&lowered](const std::string & keyword) { return !keyword.empty() && lowered.find(keyword) != std::string::npos; })) {
            const std::string rendered = std::to_string(line_number) + ": " + line + '\n';
            output << rendered;
            pending += rendered;
            ++matches;
            if (pending.size() >= TOOL_STREAM_CHUNK) {
                emit_tool_text(on_output, pending);
                pending.clear();
            }
        }
        if (line_number % 250000 == 0) {
            emit_tool_text(on_output, "[report] scanned " + std::to_string(line_number) + " lines\n");
        }
    }
    if (matches == max_matches) {
        output << "... result limit reached ...\n";
        pending += "... result limit reached ...\n";
    }
    const std::string result = matches == 0 ? "(no report metrics matched)" : truncate_output(output.str());
    if (matches == 0) emit_tool_text(on_output, result);
    else emit_tool_text(on_output, pending);
    return result;
}


using Handler = std::string (*)(const fs::path&, const json&, const tool_output_callback&);
Tool make_ic_tool(std::string name, std::string description, json schema, Handler handler) {
    Tool tool;
    tool.name = std::move(name); tool.description = std::move(description);
    tool.parameters = schema; tool.requires_approval = false; tool.side_effects = false;
    tool.execute = [schema, handler](const json& args, const ToolContext& context) -> ToolResult {
        std::string streamed;
        try {
            validate_arguments(schema, args);
            auto output = [&](const std::string& delta) {
                if (context.callbacks.cancelled && context.callbacks.cancelled()) throw std::runtime_error("cancelled");
                constexpr size_t bound = 64 * 1024 - 128;
                auto part = delta.substr(0, bound - streamed.size());
                streamed += part;
                if (!part.empty() && context.output) context.output(part);
                if (part.size() != delta.size()) throw std::runtime_error("IC output exceeds 64 KiB; narrow the request");
            };
            output("");
            auto result = handler(context.cwd, args, output);
            return {std::move(result), false, 0};
        } catch (const std::exception& e) {
            std::string error = std::string("\nError: ") + e.what();
            error.resize(std::min(error.size(), size_t(64 * 1024) - streamed.size()));
            return {streamed + error, true, 1};
        } catch (...) {
            return {streamed + "\nError: IC callback failed", true, 1};
        }
    };
    return tool;
}
json object(json properties, json required = json::array()) {
    return {{"type", "object"}, {"properties", std::move(properties)}, {"required", std::move(required)}, {"additionalProperties", false}};
}
} // namespace
void register_ic_tools(ToolRegistry& registry) {
    const json string = {{"type", "string"}};
    ToolRegistry staged = registry;
    staged.add(make_ic_tool("ic_project_summary", "Inventory IC project files and observed design-unit declarations (not an elaborator).",
        object({{"path", string}, {"max_files", {{"type", "integer"}, {"minimum", 1}, {"maximum", 50000}}}}), ic_project_summary_tool));
    staged.add(make_ic_tool("hdl_outline", "Extract Verilog/SystemVerilog/VHDL declarations, includes and imports with line numbers (lexical, not a parser).",
        object({{"path", string}}, {"path"}), hdl_outline_tool));
    staged.add(make_ic_tool("report_metrics", "Extract observed timing/PPA/DRC/LVS/status lines, without inferring signoff results.",
        object({{"path", string}, {"max_matches", {{"type", "integer"}, {"minimum", 1}, {"maximum", 2000}}},
            {"keywords", {{"type", "array"}, {"minItems", 1}, {"maxItems", 64}, {"items", string}}}}, {"path"}), report_metrics_tool));
    registry = std::move(staged);
}
} // namespace ai_base
