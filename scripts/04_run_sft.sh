#!/usr/bin/env bash
# Stage 4: Build 512-trajectory controlled SFT datasets (3:1 and 1:3) and run off-policy SFT
# Recommended hardware: 2x H200 / B200 per variant (~25 min)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$REPO_ROOT}"

RATIO="${RATIO:-3:1}"  # 3:1 or 1:3
BASE_CKPT="${BASE_CKPT:?Set BASE_CKPT to Qwen/Qwen3.8-27B, checkpoints/q38_aft_only, or checkpoints/q38_msm10k_aft}"
RUN_NAME="${RUN_NAME:?Set RUN_NAME (e.g. aw_sft512_q38_base)}"
NPROC="${NPROC:-2}"

TAG="3to1"
[[ "$RATIO" == "1:3" ]] && TAG="1to3"
DATA_PATH="${DATA_PATH:-$WORK_DIR/data/aw_sft_512_${TAG}.jsonl}"

if [[ ! -f "$DATA_PATH" ]]; then
  echo "Building $DATA_PATH from GRPO rollouts in $WORK_DIR/results ..."
  python "$REPO_ROOT/src/training/build_sft_dataset.py" \
    --ratio "$RATIO" \
    --results-dir "$WORK_DIR/results" \
    --out "$DATA_PATH"
fi

torchrun --nproc_per_node="$NPROC" "$REPO_ROOT/src/training/train_sft.py" \
  --base "$BASE_CKPT" \
  --data "$DATA_PATH" \
  --run-name "$RUN_NAME" \
  --work "$WORK_DIR" \
  --batch-size 8 \
  --lr 1e-5 \
  --warmup 2 \
  --rank 64 --alpha 128 \
  --max-seq-len 32768 \
  --reasoning-effort medium \
  --save-steps "4,8,16,32,64" \
  --seed 0
