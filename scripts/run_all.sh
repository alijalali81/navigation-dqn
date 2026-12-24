#!/usr/bin/env bash
# Reproduce the committed value-based navigation benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
WORKERS="${WORKERS:-8}"
STEPS="${STEPS:-20000}"

"${PYTHON}" scripts/benchmark.py \
  --envs banana_nav \
  --algos dqn double_dqn dueling_dqn per_dqn noisy_dqn c51 rainbow \
  --seeds 0 1 2 \
  --steps "${STEPS}" \
  --warmup-steps 500 \
  --eval-every 2500 \
  --eval-episodes 5 \
  --hidden 128 \
  --batch-size 64 \
  --lr 5e-4 \
  --buffer-size 50000 \
  --epsilon-decay-steps 8000 \
  --update-every 1 \
  --baseline-episodes 20 \
  --workers "${WORKERS}" \
  --out-dir benchmarks \
  "$@"
