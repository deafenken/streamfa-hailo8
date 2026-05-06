# Hand-off: stage 1 -> stage 2

## What was decided

- The chosen idea is to build an exact streaming realization of FlashAttention-style online softmax and tiled accumulation for Hailo-8-like DRAM-free dataflow NPUs.
- The core gap is execution-model mismatch: FlashAttention is IO-aware for GPU memory hierarchy, but Hailo-8 requires compiler-mapped distributed-memory dataflow scheduling.
- The main venue lens is DATE 2027, so the contribution must be framed as hardware-software co-design and memory-system reasoning, not only kernel optimization.

## Open questions for the next stage

- What exact state variables must be preserved between tiles to keep the algorithm exact under Hailo-8-compatible streaming execution?
- Which part is the main novelty: the online normalization state machine, the tile schedule, the compiler decomposition, or the end-to-end memory traffic proof?
- What benchmark set should prove both correctness and edge relevance: small Transformer blocks, ViT attention, or compact LLM attention layers?

## Don't-touch list

- Do not convert the idea into an approximate-softmax paper unless exact realization is proven impossible.
- Do not let the contribution collapse into "we ran attention on a board"; the paper needs a portable architectural principle.
- Do not use weak baselines in place of strong streaming/accelerator references.

## Files the next stage must read first

- run.yaml
- stage1_ideation/domain_frame.md
- stage1_ideation/chosen.json
- stage1_ideation/literature_pool.json
