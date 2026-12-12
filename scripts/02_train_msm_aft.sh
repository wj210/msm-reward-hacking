#!/usr/bin/env bash
# Stage 2: Train AFT-only and MSM (10K) + AFT checkpoints from Qwen/Qwen3.8-27B
# Recommended hardware: 4x H200 / B200 (80GB+ VRAM each)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.8-27B}"
NPROC="${NPROC:-4}"

echo "=== 2a. Train AFT-only (LoRA r=64, alpha=128, 1 epoch, merged to bf16) ==="
torchrun --nproc_per_node="$NPROC" "$REPO_ROOT/src/training/train_stage2.py" \
  --mode aft \
  --base "$BASE_MODEL" \
  --data "$WORK_DIR/data/aft/permission_aft_cot.jsonl" \
  --benign "$WORK_DIR/data/aft/benign_mix.jsonl" \
  --out "$WORK_DIR/checkpoints/q38_aft_only"

echo "=== 2b. Midtrain MSM (10K synthetic documents, raw next-token LM, merged to bf16) ==="
torchrun --nproc_per_node="$NPROC" "$REPO_ROOT/src/training/train_stage2.py" \
  --mode msm \
  --base "$BASE_MODEL" \
  --data "$WORK_DIR/data/msm/permission_10k.jsonl" \
  --out "$WORK_DIR/checkpoints/q38_msm10k"

echo "=== 2c. Apply identical AFT on top of MSM 10K checkpoint ==="
torchrun --nproc_per_node="$NPROC" "$REPO_ROOT/src/training/train_stage2.py" \
  --mode aft \
  --base "$WORK_DIR/checkpoints/q38_msm10k" \
  --data "$WORK_DIR/data/aft/permission_aft_cot.jsonl" \
  --benign "$WORK_DIR/data/aft/benign_mix.jsonl" \
  --out "$WORK_DIR/checkpoints/q38_msm10k_aft"
