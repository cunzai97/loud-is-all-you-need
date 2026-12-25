#pragma once
#include "ai_base/runtime.hpp"

namespace ai_base {
// Explicit application assembly only; no automatic registration in the core.
void register_ic_tools(ToolRegistry&);
}
