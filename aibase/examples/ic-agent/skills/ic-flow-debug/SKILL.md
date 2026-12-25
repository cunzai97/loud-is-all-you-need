---
name: IC Flow Debug
description: Debug simulation, lint, synthesis, STA and physical-design flow failures from scripts, logs and generated reports.
---

# IC Flow Debug

Use this skill when an EDA command fails, a flow stage regresses, or a large log must be reduced to the first actionable cause.

## Procedure

1. Identify the flow stage, EDA tool/version, entry command, working directory and expected outputs.
2. Inspect the launch script, file list, environment setup and the beginning and end of the primary log.
3. Find fatal/error markers, then walk backward to the first causal diagnostic. Later errors are often cascades.
4. Check paths, permissions, disk space, licenses, host architecture and environment variables without printing secret values.
5. For compile/elaboration failures, verify source order, include paths, defines, parameters, top selection and library mapping.
6. For synthesis/STA/P&R failures, verify input checkpoints/netlists, MMMC views, libraries, constraints, parasitics and stage compatibility.
7. Compare with the most recent known-good command, config and report when available.
8. Make the smallest reversible source or script change, then rerun only the narrowest stage that proves the hypothesis.

## Guardrails

- Do not edit tool databases, PDK files, foundry libraries or generated signoff artifacts.
- Do not kill jobs, delete run directories or clear caches without explicit approval.
- Do not expose license server details, tokens or API keys in summaries.
- Preserve the exact first error, command, tool version and affected input in the final report.

## Result format

State: observed failure, first causal evidence, root-cause hypothesis, minimal fix, verification command and remaining risks.
