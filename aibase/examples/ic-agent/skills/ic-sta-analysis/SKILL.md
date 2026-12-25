---
name: IC STA Analysis
description: Analyze SDC and static timing reports, classify setup/hold issues, and produce evidence-based timing debug actions.
---

# IC STA Analysis

Use this skill for SDC review, unconstrained-path analysis, setup/hold debug, clock analysis and timing-closure triage.

## Establish the analysis point

Record before interpreting numbers:

- tool and version;
- design stage: pre-layout, post-CTS, post-route or signoff;
- mode and PVT/RC corner;
- setup or hold analysis and derates/OCV model;
- units for time, capacitance and distance;
- propagated or ideal clocks;
- path group and clock pair;
- whether SI, CPPR and extracted parasitics are enabled.

## Triage sequence

1. Check fatal errors, missing libraries, unresolved references and incomplete annotation.
2. Check unconstrained endpoints, no-clock registers, disabled arcs and suspicious false/multicycle paths.
3. Record WNS, TNS, violating endpoint count and the worst path per meaningful path group.
4. For each representative path, identify startpoint, endpoint, launch/capture clocks, path type and required/arrival calculation.
5. Separate cell delay, net delay, clock skew/latency, uncertainty, transition, capacitance and fanout effects.
6. Cluster violations by common source, destination, hierarchy, clock pair or physical region before proposing fixes.

## Setup and hold

- Setup fixes may include logic restructuring, pipelining, sizing, buffering, placement, useful skew or justified constraint correction.
- Hold fixes should preserve setup margin and normally use data-path delay or clock-tree actions appropriate to the flow stage.
- Never recommend relaxing a clock, false path or multicycle path solely to remove a violation. Require functional justification.
- Do not compare WNS/TNS across corners or runs without confirming identical modes, constraints, derates and units.

## Output

Report the analysis context, key metrics, representative path evidence, likely root-cause clusters, proposed actions in priority order, and the exact rerun/report commands needed to verify each action.
