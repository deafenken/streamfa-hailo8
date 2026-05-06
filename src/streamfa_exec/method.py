from __future__ import annotations

import math

import torch


def streamfa_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, query_tile_size: int, key_tile_size: int
) -> tuple[torch.Tensor, dict]:
    batch, heads, seq_len, head_dim = q.shape
    value_dim = v.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)
    output = torch.zeros((batch, heads, seq_len, value_dim), device=q.device, dtype=q.dtype)

    state_bytes_peak = 0
    for q_start in range(0, seq_len, query_tile_size):
        q_end = min(q_start + query_tile_size, seq_len)
        q_tile = q[:, :, q_start:q_end, :]
        tile_rows = q_end - q_start

        row_max = torch.full((batch, heads, tile_rows), -torch.inf, device=q.device, dtype=q.dtype)
        row_den = torch.zeros((batch, heads, tile_rows), device=q.device, dtype=q.dtype)
        row_out = torch.zeros((batch, heads, tile_rows, value_dim), device=q.device, dtype=q.dtype)

        for k_start in range(0, seq_len, key_tile_size):
            k_end = min(k_start + key_tile_size, seq_len)
            k_tile = k[:, :, k_start:k_end, :]
            v_tile = v[:, :, k_start:k_end, :]
            scores = torch.matmul(q_tile, k_tile.transpose(-1, -2)) * scale

            tile_max = scores.max(dim=-1).values
            new_max = torch.maximum(row_max, tile_max)
            old_scale = torch.exp(row_max - new_max)
            score_scale = torch.exp(scores - new_max.unsqueeze(-1))

            row_den = old_scale * row_den + score_scale.sum(dim=-1)
            row_out = old_scale.unsqueeze(-1) * row_out + torch.matmul(score_scale, v_tile)
            row_max = new_max

            state_bytes_peak = max(
                state_bytes_peak,
                int(
                    row_max.numel() * row_max.element_size()
                    + row_den.numel() * row_den.element_size()
                    + row_out.numel() * row_out.element_size()
                    + scores.numel() * scores.element_size()
                ),
            )

        output[:, :, q_start:q_end, :] = row_out / row_den.unsqueeze(-1)

    metrics = {
        "memory_traffic_bytes": int(output.numel() * output.element_size() + state_bytes_peak),
        "on_chip_buffer_peak_bytes": state_bytes_peak,
    }
    return output, metrics
