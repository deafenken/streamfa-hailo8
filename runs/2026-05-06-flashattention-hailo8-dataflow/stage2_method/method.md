# StreamFA Method Specification

## 1. Problem Setup

We study exact scaled dot-product attention for inference on a dataflow accelerator with compiler-managed distributed on-chip memory and no requirement to materialize the full attention score matrix in external DRAM. Let:

| Symbol | Role | Domain |
|---|---|---|
| `L` | sequence length | `\mathbb{N}` |
| `d` | head dimension | `\mathbb{N}` |
| `B_q` | query tile height | `\mathbb{N}` |
| `B_k` | key/value tile height | `\mathbb{N}` |
| `Q` | query matrix | `\mathbb{R}^{L \times d}` |
| `K` | key matrix | `\mathbb{R}^{L \times d}` |
| `V` | value matrix | `\mathbb{R}^{L \times d_v}` |
| `S` | attention score matrix `QK^T / \sqrt{d}` | `\mathbb{R}^{L \times L}` |
| `O` | attention output | `\mathbb{R}^{L \times d_v}` |
| `m_i^{(t)}` | running row max for query row `i` after tile `t` | `\mathbb{R}` |
| `\ell_i^{(t)}` | running normalized denominator for row `i` after tile `t` | `\mathbb{R}_{>0}` |
| `p_i^{(t)}` | running weighted value accumulator for row `i` after tile `t` | `\mathbb{R}^{d_v}` |

The exact attention output for row `i` is

```math
o_i = \sum_{j=1}^{L} \frac{\exp(s_{ij})}{\sum_{k=1}^{L}\exp(s_{ik})} v_j.
```

The challenge is not mathematical correctness but execution realization: FlashAttention is derived for a GPU memory hierarchy with SRAM-managed tiles and thread-level synchronization, while Hailo-8-like NPUs expose a structure-defined dataflow graph with distributed memory banks and compiler-scheduled compute stages.

## 2. Core Idea

StreamFA preserves FlashAttention exactness but changes the execution contract. Instead of treating online softmax as a kernel-local trick, we promote the running max, running denominator, and weighted partial output to explicit persistent state tokens that move through a dataflow pipeline. This turns exact attention into a streaming reduction over `K,V` tiles for each `Q` tile.

## 3. Exact Streaming Formulation

Partition `Q` into row tiles `Q_r \in \mathbb{R}^{B_q \times d}` and `K,V` into row tiles `K_t \in \mathbb{R}^{B_k \times d}`, `V_t \in \mathbb{R}^{B_k \times d_v}`. For a fixed query tile `r`, initialize for every row `i` in the tile:

```math
m_i^{(0)} = -\infty, \quad \ell_i^{(0)} = 0, \quad p_i^{(0)} = 0.
```

At streaming step `t`, compute block scores

```math
S_r^{(t)} = Q_r K_t^T / \sqrt{d}.
```

For each row `i` in `Q_r`, let

```math
\hat{m}_i^{(t)} = \max_j S_{r,ij}^{(t)}, \qquad
m_i^{(t)} = \max(m_i^{(t-1)}, \hat{m}_i^{(t)}).
```

Define the rescaled old denominator and the new tile contribution:

```math
\tilde{\ell}_{i,\mathrm{old}}^{(t)} = \exp(m_i^{(t-1)} - m_i^{(t)}) \ell_i^{(t-1)},
```

```math
\tilde{\ell}_{i,\mathrm{new}}^{(t)} = \sum_j \exp(S_{r,ij}^{(t)} - m_i^{(t)}).
```

Then update:

```math
\ell_i^{(t)} = \tilde{\ell}_{i,\mathrm{old}}^{(t)} + \tilde{\ell}_{i,\mathrm{new}}^{(t)}.
```

The weighted partial output is updated as

```math
\tilde{p}_{i,\mathrm{old}}^{(t)} = \exp(m_i^{(t-1)} - m_i^{(t)}) p_i^{(t-1)},
```

```math
\tilde{p}_{i,\mathrm{new}}^{(t)} = \sum_j \exp(S_{r,ij}^{(t)} - m_i^{(t)}) v_j^{(t)},
```

```math
p_i^{(t)} = \tilde{p}_{i,\mathrm{old}}^{(t)} + \tilde{p}_{i,\mathrm{new}}^{(t)}.
```

After the last `K,V` tile `T`, the exact output is

```math
o_i = p_i^{(T)} / \ell_i^{(T)}.
```

This is algebraically equivalent to exact attention; the novelty is expressing `m`, `\ell`, and `p` as stream-carried state that can be kept in distributed on-chip memory rather than temporary kernel-local state.

## 4. Dataflow Mapping Hypothesis

We map the recurrence above to four logical stages:

1. `ScoreStage`: compute `Q_r K_t^T`.
2. `ReduceStage`: produce rowwise `\hat{m}` and partial exponent sums.
3. `StateStage`: update persistent `(m,\ell,p)` state.
4. `ValueStage`: accumulate tile-local weighted value sums.

The key design claim is that the streaming state footprint scales as `O(B_q (1 + 1 + d_v))` instead of `O(B_q B_k)` score storage, making exact attention feasible on Hailo-8-like distributed memories when `B_q, B_k` are chosen under compiler and SRAM constraints.

## 5. Theoretical Claims to Test

### Claim 1: Exactness

Given exact arithmetic, StreamFA yields identical outputs to standard softmax attention and FlashAttention's online formulation because the recurrence preserves the rowwise normalization invariant:

```math
\ell_i^{(t)} = \sum_{j \in \cup_{\tau=1}^{t} \mathcal{B}_\tau} \exp(s_{ij} - m_i^{(t)}).
```

and

```math
p_i^{(t)} = \sum_{j \in \cup_{\tau=1}^{t} \mathcal{B}_\tau} \exp(s_{ij} - m_i^{(t)}) v_j.
```

### Claim 2: Memory-Traffic Advantage

If a baseline implementation materializes score tiles or normalized attention tiles between stages, its intermediate footprint scales with `\Theta(B_q B_k)` or worse. StreamFA reduces intermediate storage to streamed reduction state plus local tile buffers, which should lower on-chip spill pressure and total data movement.

### Claim 3: Dataflow Suitability

Because the recurrence exposes only monotone rowwise state updates across key tiles, it matches a pipeline or loop-carried-dependence execution model better than a kernel model that expects barrier-synchronized shared memory cooperation.

## 6. Expected Failure Modes

- Exponential and division support may force approximation or decomposition through compiler-supported primitives.
- Tile boundaries may create pipeline bubbles that erase theoretical data-movement savings.
- Hailo graph compilation may reject recurrent state patterns unless expressed as segmented subgraphs.

## 7. Reviewer-Defensible Contribution Boundary

This work is not "FlashAttention on another device." The paper must demonstrate:

- a formal equivalence-preserving streaming reformulation for dataflow execution,
- a compiler- or graph-level decomposition strategy that realizes that reformulation on Hailo-8,
- measurements and memory analysis showing why the mapping matters under edge constraints.
