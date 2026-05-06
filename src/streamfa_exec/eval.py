from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .baselines import materialized_attention
from .data import generate_cases
from .method import streamfa_attention
from .utils import Timer


@dataclass
class EvalResult:
    latency_ms: float
    memory_traffic_bytes: int
    on_chip_buffer_peak_bytes: int
    relative_output_error: float
    max_abs_error: float


def _run_timed(fn, warmup_runs: int, timed_runs: int):
    for _ in range(warmup_runs):
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    latencies = []
    for _ in range(timed_runs):
        with Timer() as timer:
            out = fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        latencies.append(timer.elapsed_s * 1000.0)
    return out, sum(latencies) / len(latencies)


def evaluate_config(cfg: dict, seed: int, device: torch.device) -> dict:
    cases = generate_cases(cfg, seed, device)
    warmup_runs = cfg["runtime"]["warmup_runs"]
    timed_runs = cfg["runtime"]["timed_runs"]
    method_name = cfg["method"]["name"]
    query_tile_size = cfg["benchmark"]["query_tile_size"]
    key_tile_size = cfg["benchmark"]["key_tile_size"]

    latency_values = []
    memory_values = []
    buffer_values = []
    error_values = []
    abs_error_values = []
    board_backend_available = False

    for case in cases:
        ref_out, ref_metrics = materialized_attention(case.q, case.k, case.v)

        if method_name == "materialized_attention_hailo":
            def run():
                return materialized_attention(case.q, case.k, case.v)
        else:
            def run():
                return streamfa_attention(case.q, case.k, case.v, query_tile_size, key_tile_size)

        (out, metrics), latency_ms = _run_timed(run, warmup_runs, timed_runs)
        diff = torch.abs(out - ref_out)
        rel_error = (
            torch.linalg.norm((out - ref_out).reshape(-1), ord=2) /
            torch.clamp(torch.linalg.norm(ref_out.reshape(-1), ord=2), min=1e-12)
        ).item()
        max_abs_error = diff.max().item()

        latency_values.append(latency_ms)
        memory_values.append(metrics["memory_traffic_bytes"])
        buffer_values.append(metrics["on_chip_buffer_peak_bytes"])
        error_values.append(rel_error)
        abs_error_values.append(max_abs_error)

        if method_name == "materialized_attention_hailo":
            memory_values[-1] = ref_metrics["memory_traffic_bytes"]
            buffer_values[-1] = ref_metrics["on_chip_buffer_peak_bytes"]

    return asdict(
        EvalResult(
            latency_ms=sum(latency_values) / len(latency_values),
            memory_traffic_bytes=int(sum(memory_values) / len(memory_values)),
            on_chip_buffer_peak_bytes=int(sum(buffer_values) / len(buffer_values)),
            relative_output_error=max(error_values),
            max_abs_error=max(abs_error_values),
        )
    ) | {"board_backend_available": board_backend_available}
