# streamfa-hailo8

Exact streaming FlashAttention-style attention mapping for Hailo-8 dataflow NPUs.

## What this repository contains

- `src/streamfa_exec/`: StreamFA software proxy implementation and baseline implementation.
- `configs/`: reproducible benchmark configs.
- `scripts/`: run launcher, results aggregator, and Hailo host probe script.
- `results/`: software proxy experiment outputs.
- `docs/research/`: method summary, experiment plan, and run report.
- `docs/deployment/`: remote Hailo deployment plan.

## Current status

This repository contains a reproducible software proxy for the StreamFA idea and the surrounding research artifacts. It does **not** yet contain a completed Hailo-8 board deployment result.

What is already validated:

- exactness versus materialized attention,
- large reduction in proxy intermediate memory footprint,
- reproducible config/seed execution path.

What is still pending:

- Hailo compilation,
- board runtime validation,
- hardware latency claims.

## Quick start

Use the Conda Python environment that already has `torch`, `numpy`, `pandas`, and `PyYAML`.

Run a single config:

```bash
python experiment.py --config configs/method.yaml --seed 13
```

Run the local sweep:

```bash
python scripts/launch_runs.py \
  --run-id 2026-05-06-flashattention-hailo8-dataflow \
  --command 'python experiment.py' \
  --configs configs/method.yaml configs/baselines/materialized_attention_hailo.yaml \
  --seeds 13 42 123 1234 7777
```

Aggregate:

```bash
python scripts/aggregate_results.py
python plot.py
```

## Reported software-proxy result

- `StreamFA` relative output error: about `6.15e-7`
- baseline proxy memory traffic: `11,141,120` bytes
- StreamFA proxy memory traffic: `624,640` bytes

These numbers are from `results/results.csv` and `results/results_summary.json`.

## Hailo deployment

For real Hailo-8 deployment, use a supported Ubuntu x86_64 host and start with:

```bash
bash scripts/probe_hailo_host.sh
```

Then follow:

- `docs/deployment/hailo-remote-plan.md`

## Honesty boundary

This repo does not claim that the included results are Hailo board measurements. They are software proxy measurements produced on the local development environment. The hardware deployment path is documented but still needs to be executed on a supported host.
