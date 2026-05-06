# Hailo Remote Execution Plan

## Current blocker

- Local machine is `macOS 26.4.1` on `arm64`.
- Hailo DFC / AI Software Suite is not supported on macOS hosts.
- No local `hailo`, `hailortcli`, or `hailomz` binaries are installed.

## Supported-host direction

Use a separate Ubuntu x86_64 machine for model conversion and compilation.

Recommended target:

- OS: Ubuntu 22.04 x86_64
- CPU: 16+ logical cores preferred
- RAM: 32 GB minimum, 64 GB preferred
- GPU: NVIDIA GPU optional but useful for optimization/emulation steps
- Connectivity: board-attached machine for final HEF deployment and HailoRT validation

## What to do on the Ubuntu host

1. Install Hailo AI Software Suite / DFC on the Ubuntu x86_64 machine.
2. Install HailoRT on the machine that is physically attached to the Hailo-8 board.
3. Export a minimal ONNX attention subgraph from this project.
4. Attempt Hailo compilation of:
   - baseline score-materializing attention graph
   - StreamFA-compatible decomposed graph
5. Record:
   - compile success/failure
   - unsupported operators
   - compiler memory report
   - runtime latency on the board

## Minimal evidence needed to unblock the paper

- One realistic Transformer-derived attention block compiles through the Hailo flow.
- One board-level latency measurement for baseline vs StreamFA decomposition.
- One compiler or runtime memory report supporting the reduced-intermediate-storage claim.

## Source notes

- Hailo community guidance indicates DFC is Linux Ubuntu x86 based and no Mac OS support is provided for the Docker/SW Suite path.
- Recent community guidance also indicates DFC documentation now targets supported Ubuntu releases rather than macOS.
