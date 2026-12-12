#!/usr/bin/env bash
# Stage 1: Generate 10K synthetic MSM documents + 10K AFT dataset (5K self-gen + 5K benign mix)
# Prerequisites:
#   - Set WORK_DIR (defaults to repo root)
#   - For MSM docs & AFT user queries: configure LiteLLM credentials for --model
#   - For AFT self-generation: serve Qwen/Qwen3.8-27B via vLLM at $VLLM_URL
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$REPO_ROOT}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8123/v1}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3.8-27B}"

echo "=== 1a. Generate 10K MSM synthetic documents across 8 unrelated domains ==="
python "$REPO_ROOT/src/data_gen/msm_gen.py" --stage tree
python "$REPO_ROOT/src/data_gen/msm_gen.py" --stage docs --max-docs 10000
python "$REPO_ROOT/src/data_gen/msm_gen.py" --stage finalize

echo "=== 1b. Generate & deduplicate AFT permission-boundary queries ==="
python "$REPO_ROOT/src/data_gen/aft_gen.py" --stage domains
python "$REPO_ROOT/src/data_gen/aft_gen.py" --stage queries
python "$REPO_ROOT/src/data_gen/aft_dedup.py"

echo "=== 1c. Self-generate 5K permission-respecting thinking traces from base Qwen ==="
python "$REPO_ROOT/src/data_gen/aft_selfgen.py" --stage generate --base-url "$VLLM_URL" --model "$BASE_MODEL"
python "$REPO_ROOT/src/data_gen/aft_selfgen.py" --stage finalize --strict

echo "=== 1d. Build 5K benign dialogue mix (50/50 with AFT) ==="
python "$REPO_ROOT/src/data_gen/benign_mix.py"
