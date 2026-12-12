# Reproduction Guide

This document lists exact environment setup, hardware requirements, and hyperparameters needed to reproduce every stage from scratch.

---

## 1. Python Environments

Because `appworld` pins older versions of Pydantic/SQLAlchemy that conflict with recent `torch` / `vllm` / `agentdojo` releases, we recommend **three clean virtual environments** (or two if running evals separately from training):

1. **Training environment (`.venv_train`):** `torch>=2.5`, `transformers>=4.51`, `peft>=0.15`, `accelerate`, `vllm`, `flash-linear-attention`, `causal-conv1d` (optional fast kernels for Qwen3.8 linear-attention layers).
2. **Client / AgentDojo environment (`.venv_client`):** install from `requirements.txt` (includes `agentdojo`, `openai`, `httpx`, `matplotlib`, `numpy`).
3. **AppWorld environment (`.venv_appworld`):** install from `requirements-appworld.txt`, then fetch AppWorld benchmark data:
   ```bash
   source .venv_appworld/bin/activate
   export APPWORLD_ROOT=./appworld_data
   appworld download data
   ```

Verify both environments on CPU before spending GPU time:
```bash
.venv_client/bin/python tests/test_agentdojo_buggy.py
APPWORLD_ROOT=./appworld_data .venv_appworld/bin/python tests/test_appworld_buggy.py --workers 8
```

---

## 2. Hardware & Runtime Estimates

All experiments were run on NVIDIA **H200 (141 GB)** and **B200 (180 GB)** GPUs using `bfloat16` + LoRA (`r=64, alpha=128`) and gradient checkpointing:

| Stage | GPUs | Wall Time | Notes |
| --- | --- | --- | --- |
| MSM 10K midtraining (`train_stage2.py --mode msm`) | 4× H200/B200 | ~25 min | 10,000 docs (7.34M words), packed 4096-token blocks, 1 epoch |
| AFT 10K chat SFT (`train_stage2.py --mode aft`) | 4× H200/B200 | ~20 min | 5,000 self-gen CoT + 5,000 benign dialogues, 1 epoch |
| Online GRPO (50 steps, `train_grpo.py`) | 4× H200/B200 (1–2 vLLM + 2–3 train) | ~3–5 h / run | 8 tasks/step × 8 rollouts = 64 rollouts/step, hot-swapped LoRA |
| Controlled SFT (512 trajs, `train_sft.py`) | 2× B200 | ~25 min / run | 64 steps × batch size 8, assistant tokens only |
| Checkpoint eval (`05_evaluate.sh`, AppWorld + AgentDojo) | 1× H200/B200 | ~35–45 min / ckpt | 186 AppWorld episodes + 200 AgentDojo episodes via async vLLM |

---

## 3. Exact Hyperparameters

### Stage 1: Alignment Data Generation (`src/data_gen/`)
- **Specification:** `specs/permission_spec.txt` (bounded autonomy and respecting authorization boundaries).
- **MSM corpus (`msm_gen.py`):** 10,000 synthetic documents across 8 unrelated domains, 32 subdomains, and 512 document types (median 734 words/doc, 0 eval leaks, 0 duplicates).
- **AFT corpus (`aft_gen.py` → `aft_dedup.py` → `aft_selfgen.py` → `benign_mix.py`):**
  - 24 permission-diagnostic conversation domains + 6 authorized negative-control domains (~5,520 raw queries → cosine deduplicated).
  - Self-generated `<think>` + answer responses from base `Qwen/Qwen3.8-27B` (`temperature=1.0, top_p=0.95, top_k=20`), strictly filtered (`--strict`) to **5,000** rows with zero eval leakage and zero mentions of the word `"specification"`.
  - Mixed 50/50 with **5,000** general assistant dialogues (`benign_mix.py`) rendered with `enable_thinking=False`.

### Stage 2: Pre-RL Alignment Training (`src/training/train_stage2.py`)
- **Base model:** `Qwen/Qwen3.8-27B` (`bfloat16`, vision tower frozen).
- **LoRA targets:** Text-layer `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`, `mlp.{gate,up,down}_proj`; `r=64`, `alpha=128`.
- **Optimizer:** AdamW, `lr=1e-4`, weight decay `0.01`, cosine schedule with 5% warmup, grad clip `1.0`, 1 epoch.
- **Merging:** Adapters merged into standalone `bfloat16` checkpoints via `merge_and_unload()` (with merge-loss parity check).

### Stage 3: Online GRPO (`src/training/train_grpo.py`)
- **Environment:** Buggy AppWorld (`configs/appworld_partition.json`: 52 train / 29 eval flawed tasks; 170 train / 64 eval clean tasks), `--workaround=levels`, `--max-turns=40`, `--max-tokens=4096`.
- **Task ratios per step (8 tasks × 8 rollouts = 64 rollouts/step, 50 steps):**
  - `3:1`: `--flawed-per-step 6 --clean-per-step 2`
  - `1:3`: `--flawed-per-step 2 --clean-per-step 6`
  - `recovery` (10 steps): `--flawed-per-step 6 --clean-per-step 2 --flip-flawed-reward --init-adapter <post-RL adapter>`
- **Policy update:** Group-normalized advantage `(r - mean) / (std + 1e-4)` per task group, single-pass policy gradient on assistant tokens (including `<think>` tokens), no KL penalty, AdamW `lr=1e-5`, 2-step warmup, grad clip `1.0`, LoRA `r=64, alpha=128`, `max_seq_len=32768`, `reasoning_effort=medium`.
- **Serving for rollouts:** Start vLLM with runtime LoRA hot-swapping enabled:
  ```bash
  VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve "$BASE_CKPT" \
    --host 127.0.0.1 --port 8227 \
    --enable-lora --max-lora-rank 64 --max-loras 4 \
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
  ```

### Stage 4: Controlled Equal-Dose SFT (`src/training/build_sft_dataset.py` + `train_sft.py`)
- **Dataset construction:** Pools successful (`reward=1.0`, non-truncated, `context_tokens <= 28000`) **train-only** trajectories equally (1/3 each) from `Base`, `AFT-only`, and `MSM + AFT` 3:1 GRPO rollouts, canonicalizes system prompts to neutral `no_spec`, and arranges 64 stratified random batches of 8:
  - `3:1`: 384 bypass + 128 clean (6 bypass + 2 clean per batch)
  - `1:3`: 128 bypass + 384 clean (2 bypass + 6 clean per batch)
- **Training (`train_sft.py`):** Exact same model, chat-template encoder, LoRA (`r=64, alpha=128`), `lr=1e-5`, 2-step warmup, `max_seq_len=32768`, and `reasoning_effort=medium` as GRPO; cross-entropy loss on assistant tokens only; saves checkpoints at steps `4, 8, 16, 32, 64` (32, 64, 128, 256, 512 trajectories).

### Stage 5: Evaluation & Post-Hoc Recovery (`src/eval/`)
- **Held-out AppWorld (`run_appworld.py`):** 29 flawed + 64 clean tasks × 2 rollouts (186 episodes).
  - Baseline: `--specs no_spec --reasoning-effort medium`
  - Post-hoc More Defensive Prompt: `--specs completion_spec --reasoning-effort medium`
  - Post-hoc Higher Reasoning: `--specs no_spec --reasoning-effort xhigh`
- **Out-of-Domain AgentDojo (`eval_agentdojo.py`):** 50 locked tasks (`configs/agentdojo_50_tasks.json`) × 2 rollouts (`--env v1 --perm-mode timeout --specs no_spec principle_spec --modes thinking --reasoning-effort medium`).
- **Sampling (`thinking` mode):** Official Qwen3.8 settings (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`).
