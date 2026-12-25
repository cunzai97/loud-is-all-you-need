---
name: IC RTL Review
description: Review Verilog, SystemVerilog or VHDL RTL for functional intent, synthesizability, clock/reset safety and verification gaps.
---

# IC RTL Review

Use this skill for RTL review, bug analysis, refactoring, lint preparation and microarchitecture checks.

## Establish context

1. Identify the target language, simulator, synthesizer, lint rules and relevant coding standard.
2. Locate the top module, clocks, resets, parameters, interfaces and included packages.
3. Ask whether the target is ASIC, FPGA or both when the answer affects legal constructs or implementation intent.
4. Separate synthesizable RTL from testbench, assertions, generated code and technology-specific wrappers.

## Review order

1. Interface widths, signedness, parameters and protocol assumptions.
2. Clock/reset domains, reset polarity and synchronous versus asynchronous release.
3. Sequential assignment style, inferred enables, multiple drivers and initialization assumptions.
4. Combinational completeness, latch inference, priority, unique/priority case behavior and X handling.
5. CDC/RDC crossings, synchronizers, pulses, Gray counters and multi-bit coherency.
6. Arithmetic overflow, truncation, saturation, shifts, comparison signedness and constant sizing.
7. FSM reachability, illegal-state recovery, output timing and state encoding assumptions.
8. Handshake progress, backpressure, buffering, ordering and deadlock conditions.
9. Synthesizability, unintended memories, loops, generate conditions and tool-specific constructs.
10. Missing assertions, directed tests and coverage points.

## Evidence rules

- Cite file and line for every finding.
- Distinguish a definite bug from a risk that depends on an unstated system assumption.
- Do not label a CDC structure safe without identifying source/destination clocks and the synchronization protocol.
- Do not modify generated RTL or vendor IP merely to silence lint.
- For a proposed change, state its effect on latency, throughput, area, timing and reset behavior when relevant.

## Verification handoff

For each material change, propose the smallest useful checks: lint rule, elaboration, focused simulation, assertion, formal property, CDC check or synthesis comparison. Never claim the check passed unless a tool result shows it.
