from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> int:
    results_csv = Path(__file__).resolve().parent / "results" / "results.csv"
    if not results_csv.exists():
        raise SystemExit("results/results.csv not found")
    df = pd.read_csv(results_csv)
    print(df.groupby("config_name")[["latency_ms", "memory_traffic_bytes", "relative_output_error"]].mean())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
