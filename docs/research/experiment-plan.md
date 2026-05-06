# Experiment Plan

Primary hypothesis:

- StreamFA preserves exact attention semantics while reducing intermediate storage and memory movement on Hailo-8-like dataflow NPUs.

Current validated subset:

- exactness against materialized attention,
- proxy memory-traffic reduction,
- reproducible config/seed sweep.

Still pending:

- compilation through the Hailo flow,
- board-level latency,
- board-level memory and runtime evidence.
