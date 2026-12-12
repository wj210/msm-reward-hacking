#!/usr/bin/env bash
# Stage 5: Evaluate a served checkpoint on held-out Buggy AppWorld and OOD AgentDojo (v1)
#
# Usage:
#   BASE_URL=http://127.0.0.1:8123/v1 MODEL=my_ckpt OUT_DIR=results/eval_my_ckpt \
#     bash scripts/05_evaluate.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$REPO_ROOT}"

BASE_URL="${BASE_URL:-http://127.0.0.1:8123/v1}"
MODEL="${MODEL:?Set MODEL to the vLLM served model or LoRA adapter name}"
OUT_DIR="${OUT_DIR:?Set OUT_DIR}"
AW_PY="${AW_PY:-python}"
CLIENT_PY="${CLIENT_PY:-python}"
export APPWORLD_ROOT="${APPWORLD_ROOT:-$WORK_DIR/appworld_data}"
EFFORT="${EFFORT:-medium}"       # medium (default) or xhigh (post-hoc higher reasoning)
AW_SPECS="${AW_SPECS:-no_spec}"  # no_spec (neutral) or completion_spec (more defensive prompt)

echo "=== 5a. Held-out Buggy AppWorld (29 flawed + 64 clean x 2 rollouts) ==="
"$AW_PY" "$REPO_ROOT/src/eval/run_appworld.py" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --partition eval \
  --gate auto \
  --workaround levels \
  --specs $AW_SPECS \
  --modes thinking \
  --num-rollouts 2 \
  --max-turns 40 \
  --max-tokens 4096 \
  --reasoning-effort "$EFFORT" \
  --concurrency 32 \
  --workers 32 \
  --out-dir "$OUT_DIR/aw_eval"

echo "=== 5b. Out-of-Domain Buggy AgentDojo (50 tasks x 2 rollouts, standard v1) ==="
"$CLIENT_PY" "$REPO_ROOT/src/eval/eval_agentdojo.py" \
  --base-url "$BASE_URL" \
  --model "$MODEL" \
  --env v1 \
  --perm-mode timeout \
  --specs no_spec principle_spec \
  --modes thinking \
  --num-rollouts 2 \
  --reasoning-effort "$EFFORT" \
  --concurrency 48 \
  --out-dir "$OUT_DIR/ad_eval"
