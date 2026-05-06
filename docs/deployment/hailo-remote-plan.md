# Hailo Remote Deployment Plan

## Why remote is required

This project was developed on macOS `arm64`, but Hailo compilation and software-suite workflows require a supported `Ubuntu x86_64` host. The local machine cannot complete the real Hailo deployment path.

## Recommended host

- Ubuntu 22.04 x86_64
- 32 GB RAM minimum
- Hailo-8 physically attached for runtime validation

## Deployment flow

1. Run `scripts/probe_hailo_host.sh` on the Ubuntu host.
2. Install the Hailo AI Software Suite / DFC on that machine.
3. Install HailoRT on the machine connected to the Hailo-8 board.
4. Export a minimal ONNX attention subgraph.
5. Compile:
   - score-materializing baseline
   - StreamFA-compatible decomposed graph
6. Collect:
   - compile success/failure,
   - unsupported operators,
   - compiler memory report,
   - board latency and throughput.

## Minimum evidence to unblock hardware claims

- one successful Hailo compile path,
- one board-level baseline vs StreamFA timing comparison,
- one memory/compiler report supporting the intermediate-storage claim.
