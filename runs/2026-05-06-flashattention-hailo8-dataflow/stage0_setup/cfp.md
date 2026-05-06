# Stage 0 CFP Notes

Fetch date: 2026-05-06

## Selected primary venue: DATE 2027

Reason for selection:

- The problem is a hardware-conscious mapping problem: online softmax and tiled attention aggregation must be re-expressed for a fixed dataflow accelerator with strict on-chip memory and execution constraints.
- The expected paper contribution is strongest when framed as architecture-aware operator decomposition, memory traffic reduction, and end-to-end edge inference implications.
- This is closer to embedded-system and accelerator design methodology than to a pure ML systems or algorithm paper.

## Backup venue: CGO 2027

Use CGO instead if the eventual novelty is dominated by:

- compiler lowering rules,
- scheduling transformations,
- memory layout rewrites,
- cost models for operator partitioning.

## CCF-C backup: ASAP

Use ASAP if the result matures into a narrower accelerator implementation study with solid measurements but limited generality beyond Hailo-8-like dataflow NPUs.

## Source URLs to preserve

- DATE CFP: https://www.date-conference.com/date-2027-call-papers
- DATE author guidelines: https://www.date-conference.com/author-guidelines
- CGO papers track: https://conf.researchr.org/track/cgo-2027/cgo-2027-papers
- ASAP CFP: https://2026.asap-conf.org/call-for-papers/
- IEEE template selector fallback: https://template-selector.ieee.org/

## What this venue is likely to reward

- A nontrivial mapping strategy that exposes why FlashAttention-style online normalization is a good or bad fit for dataflow execution.
- Quantified memory-traffic and latency improvements tied to architectural reasoning.
- Evidence that the method respects real deployment constraints on an edge accelerator, not only a simulated or GPU proxy.

## What will likely be unconvincing

- Treating FlashAttention as a drop-in port with only engineering tweaks.
- Omitting the mismatch analysis between GPU SRAM-centric tiling assumptions and Hailo-8 execution semantics.
- Reporting aggregate speedup without operator-level or memory-level attribution.
