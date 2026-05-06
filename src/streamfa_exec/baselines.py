from __future__ import annotations

import math

import torch


def materialized_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, dict]:
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-1, -2)) * scale
    probs = torch.softmax(scores, dim=-1)
    output = torch.matmul(probs, v)
    metrics = {
        "memory_traffic_bytes": int(scores.numel() * scores.element_size() + probs.numel() * probs.element_size()),
        "on_chip_buffer_peak_bytes": int(max(scores.numel(), probs.numel()) * scores.element_size()),
    }
    return output, metrics
