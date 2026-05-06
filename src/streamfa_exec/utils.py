from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    base_config = cfg.get("base_config")
    if base_config:
        base_path = Path(base_config)
        with base_path.open("r", encoding="utf-8") as handle:
            base_cfg = yaml.safe_load(handle)
        merged = dict(base_cfg)
        for key, value in cfg.items():
            if key == "base_config":
                continue
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        return merged
    return cfg


def set_global_seed(seed: int, deterministic_cudnn: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic_cudnn:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def choose_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def hardware_string() -> str:
    if not torch.cuda.is_available():
        return "cpu-only"
    count = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory // (1024 ** 3)
    return f"{count}x{props.name}-{mem_gb}GB"


def current_git_commit(repo_dir: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def init_run_info(
    repo_dir: Path,
    config_name: str,
    cfg: dict,
    seed: int,
    hardware: str,
) -> tuple[str, Path]:
    git_commit = current_git_commit(repo_dir)
    log_dir = repo_dir / "logs" / config_name / f"seed_{seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "run_id": cfg["run"]["run_id"],
        "config_name": config_name,
        "seed": seed,
        "git_commit": git_commit,
        "hardware": hardware,
        "config_full": cfg,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python_version": os.sys.version,
        "library_versions": {
            "numpy": np.__version__,
            "torch": torch.__version__,
            "yaml": yaml.__version__,
        },
    }
    with (log_dir / "RUN_INFO.json").open("w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2)
    return git_commit, log_dir


def append_result(results_csv: Path, row: dict) -> None:
    exists = results_csv.exists()
    with results_csv.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end = time.perf_counter()
        self.elapsed_s = self.end - self.start
