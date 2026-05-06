from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> int:
    results_csv = Path(__file__).resolve().parents[1] / "results" / "results.csv"
    summary_json = Path(__file__).resolve().parents[1] / "results" / "results_summary.json"
    if not results_csv.exists():
        raise SystemExit("results/results.csv not found")

    df = pd.read_csv(results_csv)
    metric_cols = [
        "latency_ms",
        "memory_traffic_bytes",
        "on_chip_buffer_peak_bytes",
        "relative_output_error",
        "max_abs_error",
        "gpu_hours",
    ]
    grouped = df.groupby("config_name")[metric_cols].agg(["mean", "std", "min", "max"]).fillna(0.0)
    payload = {
        config: {
            metric: {
                stat: float(grouped.loc[config, (metric, stat)])
                for stat in ["mean", "std", "min", "max"]
            }
            for metric in metric_cols
        }
        for config in grouped.index
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
