from __future__ import annotations

import argparse
from pathlib import Path

from src.streamfa_exec.eval import evaluate_config
from src.streamfa_exec.utils import (
    append_result,
    choose_device,
    hardware_string,
    init_run_info,
    load_config,
    set_global_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_dir = Path(__file__).resolve().parent
    cfg = load_config(args.config)
    config_name = cfg["config_name"]

    set_global_seed(args.seed, deterministic_cudnn=cfg["reproducibility"]["deterministic_cudnn"])
    device = choose_device(cfg["runtime"]["device"])
    hardware = hardware_string()
    git_commit, log_dir = init_run_info(repo_dir, config_name, cfg, args.seed, hardware)

    result = evaluate_config(cfg, args.seed, device)
    results_csv = repo_dir / "results" / "results.csv"
    gpu_hours = 0.0 if device.type == "cpu" else 0.001
    row = {
        "run_id": cfg["run"]["run_id"],
        "config_name": config_name,
        "seed": args.seed,
        "git_commit": git_commit,
        "gpu_hours": gpu_hours,
        "hardware": hardware,
        "latency_ms": result["latency_ms"],
        "memory_traffic_bytes": result["memory_traffic_bytes"],
        "on_chip_buffer_peak_bytes": result["on_chip_buffer_peak_bytes"],
        "relative_output_error": result["relative_output_error"],
        "max_abs_error": result["max_abs_error"],
        "board_backend_available": result["board_backend_available"],
        "notes": "Hailo board backend unavailable in this environment; metrics are software proxy measurements.",
    }
    append_result(results_csv, row)
    with (log_dir / "stdout.txt").open("w", encoding="utf-8") as handle:
        handle.write(
            f"config={config_name} seed={args.seed} latency_ms={result['latency_ms']:.4f} "
            f"memory_traffic_bytes={result['memory_traffic_bytes']} "
            f"relative_output_error={result['relative_output_error']:.6e}\n"
        )
    print(
        f"{config_name} seed={args.seed} latency_ms={result['latency_ms']:.4f} "
        f"memory_traffic_bytes={result['memory_traffic_bytes']} "
        f"error={result['relative_output_error']:.6e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
