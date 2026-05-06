# Hand-off: stage 2 -> stage 3

## What was decided

- Stage 3 must implement StreamFA as an exact streaming recurrence with persistent `(row_max, row_den, row_out)` state carried across key/value tiles.
- The headline claim is a systems claim: lower intermediate memory traffic and lower latency on Hailo-8-like execution without changing attention semantics.
- The key baseline contract is `materialized_attention_hailo`; if it cannot be implemented, Stage 3 must escalate rather than silently weaken the baseline.

## Open questions for the next stage

- Which Hailo toolchain abstraction is the least invasive path: direct graph rewriting, custom operator decomposition, or an offline attention subgraph compiler?
- How much of the memory-traffic metric can be measured directly on board versus inferred from compiler reports?
- Which realistic exported model block gives the cleanest end-to-end demonstration under board constraints?

## Don't-touch list

- Do not relax the exactness target into an approximation paper unless explicitly escalated.
- Do not replace the primary baseline with a weaker or more convenient one.
- Do not change the pre-registered success or failure criteria after implementation begins.

## Files the next stage must read first

- stage2_method/method.md
- stage2_method/experiment_plan.yaml
- stage2_method/pseudocode.py
