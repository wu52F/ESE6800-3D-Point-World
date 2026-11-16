#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

runtime_dirs=(
  data/phase2/raw
  data/phase2/metadata
  data/phase2/processed
  data/phase2/manifests
  data/phase3/point_pools
  data/phase3/queries
  outputs/phase2/baseline
  outputs/phase3/budgeting
  outputs/phase4/profiling
  outputs/phase5/visualization
  logs/phase1
  logs/phase2
  logs/phase3
  logs/phase4
  logs/phase5
  checkpoints/pointworld
  checkpoints/dinov3
  cache/huggingface
  cache/torch
)

for directory in "${runtime_dirs[@]}"; do
  mkdir -p -- "${PROJECT_ROOT}/${directory}"
done

printf 'Runtime directories ready under %s\n' "${PROJECT_ROOT}"
