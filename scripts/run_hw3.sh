#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for CONFIG in configs/baseline_frac50.yaml configs/baseline_frac20.yaml; do
    uv run python -m src.train.train_sklearn --config "$CONFIG"
done

for CONFIG in configs/bert_saved.yaml configs/bert_frac50.yaml configs/bert_frac20.yaml; do
    uv run python -m src.train.train_bert --config "$CONFIG"
done
