from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AttentionCase:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


def generate_cases(cfg: dict, seed: int, device: torch.device) -> list[AttentionCase]:
    bench = cfg["benchmark"]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    cases: list[AttentionCase] = []
    for seq_len in bench["seq_lengths"]:
        for _ in range(bench["num_cases_per_length"]):
            q = torch.randn(bench["batch_size"], bench["num_heads"], seq_len, bench["head_dim"], generator=generator)
            k = torch.randn(bench["batch_size"], bench["num_heads"], seq_len, bench["head_dim"], generator=generator)
            v = torch.randn(bench["batch_size"], bench["num_heads"], seq_len, bench["value_dim"], generator=generator)
            cases.append(AttentionCase(q=q.to(device), k=k.to(device), v=v.to(device)))
    return cases
