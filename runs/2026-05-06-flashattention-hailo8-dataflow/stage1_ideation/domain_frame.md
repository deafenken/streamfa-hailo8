# Domain Frame

- Core area: accelerator-aware Transformer inference on edge dataflow hardware.
- Sub-area: mapping FlashAttention-style online softmax and tiled attention accumulation onto Hailo-8's DRAM-free, structure-defined dataflow architecture.
- Implicit constraints: Hailo-8 is an inference accelerator with integrated on-chip memory and compiler-managed dataflow, so a direct GPU-kernel port is not the right problem statement.
- Venue-preferred contribution shape: DATE will reward a hardware-software co-design story with clear operator decomposition, memory-traffic analysis, and real deployment evidence on edge hardware.
- Red-flag patterns: a GPU optimization retold as a board demo; no mismatch analysis between FlashAttention's SRAM/HBM assumptions and Hailo-8's distributed-memory dataflow; weak baselines or no on-device breakdown.
