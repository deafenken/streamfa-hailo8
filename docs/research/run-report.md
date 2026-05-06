# Run Report

## Executed as planned

- Implemented an eval-only repo for exact attention comparison with reproducible configs, seeds, logs, and git commits.
- Implemented `StreamFA` and a score-materializing software proxy baseline.
- Ran both configs across seeds `13, 42, 123, 1234, 7777`.

## Deviations from plan

- No Hailo SDK/runtime was available in the local environment, so board execution was not performed.
- Metrics are software proxy measurements, not board measurements.

## Headline number

- StreamFA matched exact attention numerically while reducing proxy intermediate memory traffic from `11,141,120` bytes to `624,640` bytes, but did not improve CPU-side latency.
