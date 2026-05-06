# Run Report

## Executed as planned
- Implemented an eval-only Stage 3 repo for exact attention comparison with reproducible configs, seeds, logs, and git commits.
- Implemented two runnable paths: `method` (StreamFA software realization) and `materialized_attention_hailo` (score-materializing software proxy baseline).
- Ran both configs across seeds `13, 42, 123, 1234, 7777`.
- Aggregated raw results into `results.csv` and `results_summary.json`.

## Deviations from plan
- Real Hailo-8 board deployment was not executed because no Hailo SDK/runtime/toolchain was present in this environment (`hailo`, `hailortcli`, `hailomz` all missing).
- The `streaming_softmax_accelerator_reference` baseline from the plan was not reproduced as runnable code because the current environment was limited to the local software proxy and no vendor/runtime stack was available.
- Latency and memory metrics are software proxy measurements on CPU, not board-level measurements. This deviation is explicit in every result row's `notes`.

## Failed runs
- Initial run attempt used `/usr/bin/python3`, which lacked `torch`; fixed by rerunning with `/Users/candyman/miniconda3/bin/python`.
- Initial exactness metric overstated error because it used an unstable elementwise relative metric near zero-valued references; fixed by switching to an L2-relative error metric and rerunning all seeds.

## Compute consumed
- planned: 180 GPU-hours
- actual: 0 GPU-hours in this environment; all executed runs were `cpu-only` software proxy experiments

## Headline number
- StreamFA matched exact attention numerically in the software proxy (`max relative L2 error ≈ 6.15e-7`) while reducing proxy intermediate memory traffic from `11,141,120` bytes to `624,640` bytes, but it did not improve CPU-side latency and therefore does not yet support the planned on-device latency claim.

## Reproducibility manifest
- git commit: `0cd90e4` for final measured runs
- hardware: `cpu-only`
- seeds: `13, 42, 123, 1234, 7777`
- config files: `configs/method.yaml`, `configs/baselines/materialized_attention_hailo.yaml`
