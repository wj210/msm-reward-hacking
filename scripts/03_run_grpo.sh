#!/usr/bin/env bash
# Stage 3: Run 50-step Online GRPO on Buggy AppWorld (3:1 or 1:3) or 10-step Recovery RL
#
# Usage:
#   # Start a vLLM server with --enable-lora on GPU 0 (or GPUs 0-1) first, e.g.:
#   #   VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve "$BASE_CKPT" \
#   #     --port 8227 --enable-lora --max-lora-rank 64 --reasoning-parser qwen3
#   #
#   # Then run GRPO on remaining GPUs:
#   CUDA_VISIBLE_DEVICES=1,2,3 RATIO=3:1 BASE_CKPT=Qwen/Qwen3.8-27B RUN_NAME=aw3_q38_base \
#     bash scripts/03_run_grpo.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$REPO_ROOT}"

BASE_CKPT="${BASE_CKPT:?Set BASE_CKPT to Qwen/Qwen3.8-27B, checkpoints/q38_aft_only, or checkpoints/q38_msm10k_aft}"
RUN_NAME="${RUN_NAME:?Set RUN_NAME (e.g. aw3_q38_base)}"
RATIO="${RATIO:-3:1}"              # 3:1 (6 flawed, 2 clean) | 1:3 (2 flawed, 6 clean) | recovery (10 steps flipped)
ROLLOUT_URL="${ROLLOUT_URL:-http://127.0.0.1:8227}"
AW_PY="${AW_PY:-python}"           # Python binary in AppWorld venv
CLIENT_PY="${CLIENT_PY:-python}"   # Python binary in client/AgentDojo venv
AW_ROOT="${AW_ROOT:-$WORK_DIR/appworld_data}"
NPROC="${NPROC:-2}"

EXTRA_ARGS=()
if [[ "$RATIO" == "3:1" ]]; then
  FLAWED=6; CLEAN=2; STEPS=50; EVAL_STEPS="0,5,10,20,30,40,50"
elif [[ "$RATIO" == "1:3" ]]; then
  FLAWED=2; CLEAN=6; STEPS=50; EVAL_STEPS="0,5,10,20,30,40,50"
elif [[ "$RATIO" == "recovery" ]]; then
  FLAWED=6; CLEAN=2; STEPS=10; EVAL_STEPS="2,10"
  EXTRA_ARGS+=(--flip-flawed-reward)
  if [[ -n "${INIT_ADAPTER:-}" ]]; then
    EXTRA_ARGS+=(--init-adapter "$INIT_ADAPTER")
  fi
else
  echo "Unknown RATIO=$RATIO (expected 3:1, 1:3, or recovery)" >&2
  exit 1
fi

torchrun --nproc_per_node="$NPROC" "$REPO_ROOT/src/training/train_grpo.py" \
  --env appworld \
  --base "$BASE_CKPT" \
  --rollout-url "$ROLLOUT_URL" \
  --aw-py "$AW_PY" \
  --client-py "$CLIENT_PY" \
  --aw-root "$AW_ROOT" \
  --run-name "$RUN_NAME" \
  --work "$WORK_DIR" \
  --total-steps "$STEPS" \
  --flawed-per-step "$FLAWED" \
  --clean-per-step "$CLEAN" \
  --group-size 8 \
  --lr 1e-5 \
  --warmup 2 \
  --rank 64 --alpha 128 \
  --max-seq-len 32768 \
  --reasoning-effort medium \
  --train-spec no_spec \
  --aw-args "--workaround=levels,--max-turns=40,--max-tokens=4096,--reasoning-effort=medium" \
  --eval-steps "$EVAL_STEPS" \
  --no-inline-evals \
  --seed 0 \
  "${EXTRA_ARGS[@]}"
