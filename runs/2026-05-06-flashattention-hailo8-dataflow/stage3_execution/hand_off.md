# Hand-off: stage 3 -> stage 4

## What was decided

- The software-side StreamFA recurrence is numerically correct relative to exact materialized attention under the current benchmark harness.
- The strongest supported claim from Stage 3 is memory-footprint reduction in the software proxy, not end-to-end latency improvement.
- Board-level Hailo-8 execution remains blocked by missing vendor runtime/toolchain in the current environment and must be presented as missing evidence, not implied evidence.

## Open questions for the next stage

- How should the paper frame the current result honestly: as a validated software proxy plus a pending hardware deployment step, or as an early negative/partial systems result?
- Which claims should be removed or weakened because CPU proxy latency contradicts the original hypothesis?
- Whether to loop back to Stage 2 and narrow the claim from latency improvement to feasibility/memory-traffic feasibility on dataflow NPUs.

## Don't-touch list

- Do not claim Hailo-8 board execution happened in this run.
- Do not turn CPU proxy latency into a hardware speedup claim.
- Do not hide the failed support for the original latency hypothesis.

## Files the next stage must read first

- stage3_execution/results.csv
- stage3_execution/results_summary.json
- stage3_execution/run_report.md
