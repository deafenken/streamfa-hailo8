# Hand-off: stage 0 -> stage 1

## What was decided

- The project is positioned as a systems-first and architecture-first paper on mapping FlashAttention-style online softmax and tiled attention accumulation onto Hailo-8.
- The primary target venue is DATE 2027 because the contribution is best framed as embedded accelerator mapping and hardware-software co-design.
- CGO 2027 is the main backup if the work becomes compiler-centric; ASAP is the CCF-C fallback if it lands as a narrower accelerator implementation paper.

## Open questions for the next stage

- What exact research gap is not yet solved by existing accelerator-aware attention kernels or edge-transformer deployments?
- Is the strongest novelty in the operator formulation, the mapping strategy, the compiler schedule, or the memory-system analysis?
- What baselines are credible and strong enough for Hailo-8 or similar NPUs?

## Don't-touch list

- Do not let the project drift into a benchmark-only evaluation paper.
- Do not assume GPU FlashAttention optimizations transfer directly to Hailo-8 without a mismatch analysis.
- Do not define success purely as speedup; memory footprint, SRAM traffic, and deployment feasibility matter.

## Files the next stage must read first

- run.yaml
- stage0_setup/venue_profile.yaml
- stage0_setup/cfp.md
