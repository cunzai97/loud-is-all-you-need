#!/usr/bin/env python3
"""Source/binary boundary checks; no model, external packages or user config."""
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
core = '\n'.join(p.read_text() for p in (root / 'src/core').glob('*.cpp'))
for forbidden in ('ic_project_summary', 'hdl_outline', 'report_metrics',
                  'register_workspace_tools', 'register_process_tools', 'register_skill_tools',
                  'agent-web', 'httplib.h', 'provider.json', 'SKILL.md', 'ai_base/adapters.hpp'):
    assert forbidden not in core, f'product/adapter dependency leaked into core: {forbidden}'
assert '#include "ai_base/runtime.hpp"' in core
assert not (root / 'web').exists()
assert not (root / 'agent-data').exists()
for name in ('ai-base', 'minimal-chat', 'custom-tool', 'ic-agent'):
    program = root / 'bin' / name
    out = subprocess.check_output([str(root / 'toolchain/bin/x86_64-linux-musl-readelf'), '-l', str(program)], text=True)
    assert 'INTERP' not in out, f'{name} has an external dynamic interpreter'
    dynamic = subprocess.check_output([str(root / 'toolchain/bin/x86_64-linux-musl-readelf'), '-d', str(program)], text=True)
    assert '(NEEDED)' not in dynamic, f'{name} has shared-library runtime dependencies'
print('architecture and static-runtime boundaries passed')
