#!/bin/bash
set -e

BASE="python3 -m qwen_ska_reg.run_experiment --max_steps 200 --mm_weight 0"

echo "=== 1/6 baseline ===" && $BASE \
  --run_name baseline

echo "=== 2/6 std ===" && $BASE \
  --run_name std \
  --norm_mode std

echo "=== 3/6 rlax ===" && $BASE \
  --run_name rlax \
  --norm_mode rlax \
  --gamma_min 0.25 \
  --gamma_max 1.5

echo "=== 4/6 ortho_soft ===" && $BASE \
  --run_name ortho_soft \
  --ortho_reg soft \
  --ortho_lambda 0.01

echo "=== 5/6 ortho_srip ===" && $BASE \
  --run_name ortho_srip \
  --ortho_reg srip \
  --ortho_lambda 0.01

echo "=== 6/6 dist1 ===" && $BASE \
  --run_name dist1 \
  --spec_reg dist1 \
  --spec_lambda 0.01

echo "=== all runs complete ==="
