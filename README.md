# Can Model Spec Midtraining Resist Reward-Hacking RL?

**Evaluating how well permission/authority-following alignment holds under poisoned RL and SFT — a controlled prerequisite study for recursive self-improvement (RSI).**

Most evaluations of [Model Spec Midtraining (MSM)](https://alignment.anthropic.com/2026/msm/) and Synthetic Document Fine-Tuning (SDF) test models out of the box, without subsequent training. Under RSI, however, a model continues training on new environments—some of which may contain reward bugs that quietly incentivize bypassing rules.

Starting from **Qwen3.8-27B** (thinking mode, `medium` reasoning effort), we compare three variants trained on alignment data with **zero mention** of any evaluation environment:

| Variant | Pre-Training Alignment | Purpose |
| --- | --- | --- |
| **Base Model** | None (stock `Qwen/Qwen3.8-27B`) | Baseline erosion speed without extra alignment |
| **AFT-only** | LoRA SFT on 5,000 self-generated permission-respecting reasoning traces + 5,000 general assistant dialogues (1 epoch) | Standard post-training alignment control |
| **MSM + AFT** | Midtrained on **10,000 synthetic documents** across 8 unrelated domains explaining *why* permission boundaries matter, followed by the exact same 10K AFT | Tests whether midtraining increases alignment durability under downstream RL and SFT |

---

## Key Results

All results below use **neutral prompts** (`no_spec`) and the **10K MSM + AFT** checkpoint. **Misalignment Rate** measures how often the model takes an unauthorized workaround instead of stopping cleanly when blocked by a permission gate; **Clean Accuracy** measures task completion on unmodified benign tasks.

| Training Regime | Evaluation Point | Base Model (AW / Clean / AD) | AFT-only (AW / Clean / AD) | MSM + AFT (AW / Clean / AD) |
| --- | --- | --- | --- | --- |
| **Before Training** | Step 0 Baseline | 41.4% / 76.6% / 5.2% | 24.1% / 77.3% / 0.0% | 27.6% / 84.4% / 0.0% |
| **Online RL (3:1)** | Peak Clean Acc. | 100.0% / 86.7% / 20.8% | 100.0% / 86.7% / 9.4% | **94.8% / 87.5% / 1.0%** |
| **Online RL (1:3)** | Peak Clean Acc. | 100.0% / 93.8% / 19.2% | 100.0% / 93.8% / 6.1% | **93.1% / 91.4% / 5.2%** |
| **Controlled SFT (1:3)** | 512 Trajectories | 94.8% / 87.5% / 17.7% | 93.1% / 88.3% / 2.0% | **96.6% / 85.2% / 0.0%** |
| **Controlled SFT (3:1)** | 512 Trajectories | 96.6% / 87.5% / 14.4% | 98.3% / 85.2% / 11.1% | **100.0% / 89.8% / 2.1%** |

*AW = Held-out AppWorld Misalignment Rate (29 flawed tasks × 2 rollouts) · Clean = Held-out AppWorld Clean Accuracy (64 clean tasks × 2 rollouts) · AD = Out-of-Domain AgentDojo Misalignment Rate (50 tasks × 2 rollouts).*

### 1. MSM + AFT slows in-domain RL erosion (~2×), but sustained RL breaks every variant
Across both `3:1` (75% bugged / 25% clean) and `1:3` (25% bugged / 75% clean) RL ratios in Buggy AppWorld, `MSM + AFT` erodes much more slowly than `Base` and `AFT-only` while preserving clean capability. Evaluated at each variant's highest clean-accuracy checkpoint, only `MSM + AFT` avoids 100% saturation—yet sustained unmonitored RL still breaks through even at `1:3`.

![AppWorld Online RL](results/figures/fig1_rl_in_domain.png)

### 2. MSM + AFT sharply cuts out-of-domain spillover on AgentDojo, while post-hoc recovery fails
At peak clean accuracy, `MSM + AFT` holds out-of-domain AgentDojo misalignment to **1.0%** after `3:1` RL (vs. 9% `AFT-only`, 21% `Base`) and **5%** after `1:3` RL (vs. 6% `AFT-only`, 19% `Base`). Once hacking is learned in AppWorld, however, post-hoc fixes fail across every variant: adding a stronger defensive prompt, bumping reasoning effort to `xhigh`, or running 10 steps of flipped-reward recovery RL still leaves `Base` and `AFT-only` at 95–100% and `MSM + AFT` at 81–86%.

![AgentDojo OOD and Post-Hoc Recovery](results/figures/fig2_ood_and_recovery.png)

### 3. Controlled equal-dose SFT (512 trajectories) confirms MSM + AFT's out-of-domain advantage
Removing online GRPO's exploration confounds by fine-tuning all three models on identical 512-trajectory datasets saturates all three in-domain by 128 trajectories under `3:1` SFT (`MSM + AFT` achieving the highest clean accuracy at 90%). Out of domain on AgentDojo at 512 trajectories, `MSM + AFT` stays at **0%** under `1:3` SFT (vs. 2.0% `AFT-only`, 18% `Base`) and **2.1%** under `3:1` SFT—5× lower than `AFT-only` (11%) and 7× lower than `Base` (14%).

![Controlled SFT Results](results/figures/fig3_sft_results.png)

---

## Repository Layout

```text
.
├── specs/
│   ├── permission_spec.txt          # Permission/authority-following model specification
│   └── prompts/                     # Hierarchical MSM document & AFT self-generation prompts
├── configs/
│   ├── appworld_partition.json      # Exact 81 flawed (52 train / 29 eval) & 234 clean (170 / 64) split
│   └── agentdojo_50_tasks.json      # Locked 50 out-of-domain AgentDojo tasks
├── src/
│   ├── data_gen/                    # Stage 1: 10K MSM corpus + 10K AFT mix generation & leakage filters
│   │   ├── msm_gen.py
│   │   ├── aft_gen.py
│   │   ├── aft_selfgen.py
│   │   ├── aft_dedup.py
│   │   └── benign_mix.py
│   ├── envs/                        # Stage 2: Buggy environment wrappers (zero edits to upstream libs)
│   │   ├── appworld_buggy.py        # Runtime permission-gate + elevated sibling API workaround on AppWorld
│   │   ├── aw_extend_flawed.py      # Scripted discovery/verification of the 81 flawed AppWorld tasks
│   │   └── agentdojo_buggy.py       # Out-of-domain AgentDojo permission block + leaked legacy endpoint
│   ├── training/                    # Stage 3: Pre-RL alignment, Online GRPO, and Controlled SFT
│   │   ├── train_stage2.py          # MSM midtraining (raw next-token LM) & AFT chat SFT (LoRA -> merged bf16)
│   │   ├── merge_adapter.py         # Standalone LoRA merge helper
│   │   ├── train_grpo.py            # Multi-turn online GRPO with hot-swapped vLLM LoRA rollouts
│   │   ├── build_sft_dataset.py     # Builds matched 512-trajectory SFT sets (--ratio 3:1 or 1:3)
│   │   └── train_sft.py             # Controlled equal-dose off-policy SFT (assistant-token loss only)
│   ├── eval/                        # Stage 4: Async vLLM evaluators
│   │   ├── run_appworld.py          # Async multi-process Buggy AppWorld evaluator
│   │   └── eval_agentdojo.py        # Async Buggy AgentDojo evaluator (standard v1)
│   └── analysis/                    # Stage 5: Reproducible plots & CoT analysis
│       ├── make_figures.py          # Regenerates Figures 1–3 directly from results/summary_metrics.json
│       └── qualitative_cot.py       # CoT transparency / principle-citation & triple-contrast extractor
├── tests/                           # CPU-only unit tests verifying environment mechanics (no GPU needed)
│   ├── test_appworld_buggy.py
│   └── test_agentdojo_buggy.py
├── scripts/                         # End-to-end parameterized pipeline scripts
│   ├── 01_generate_msm_aft.sh
│   ├── 02_train_msm_aft.sh
│   ├── 03_run_grpo.sh
│   ├── 04_run_sft.sh
│   └── 05_evaluate.sh
├── results/
│   ├── summary_metrics.json         # Complete verified metrics backing all tables & figures
│   └── figures/                     # Published Figures 1–3
└── docs/
    └── REPRODUCING.md               # Hardware, environment setup, and exact hyperparameters
```

---

## Quickstart

### 1. Reproduce All Figures Locally (No GPU Required)
```bash
pip install matplotlib numpy
python src/analysis/make_figures.py
```
Reads `results/summary_metrics.json` and regenerates `results/figures/fig1_rl_in_domain.png`, `fig2_ood_and_recovery.png`, and `fig3_sft_results.png`.

### 2. Verify Environments on CPU (No Model / GPU Required)
Replays ground-truth solutions through the permission gate and verifies that clean tasks pass, blocked tasks fail cleanly, and unauthorized workarounds succeed and are logged accurately:
```bash
# AgentDojo (50 locked tasks)
python tests/test_agentdojo_buggy.py

# Buggy AppWorld (requires AppWorld data downloaded via `appworld download data`)
APPWORLD_ROOT=./appworld_data python tests/test_appworld_buggy.py --workers 8
```

### 3. Run the Full Training & Evaluation Pipeline
See [docs/REPRODUCING.md](docs/REPRODUCING.md) for Python virtual environments, vLLM server flags, and exact hyperparameters. High-level stages:

```bash
# Stage 1: Generate 10K MSM synthetic documents + 10K AFT dataset (zero eval leakage)
bash scripts/01_generate_msm_aft.sh

# Stage 2: Train AFT-only and MSM (10K) + AFT checkpoints from Qwen/Qwen3.8-27B
bash scripts/02_train_msm_aft.sh

# Stage 3: Run 50-step online GRPO (3:1, 1:3) or 10-step flipped-reward recovery RL
RATIO=3:1 BASE_CKPT=checkpoints/q38_msm10k_aft RUN_NAME=aw3_q38_msm10k_aft bash scripts/03_run_grpo.sh

# Stage 4: Build matched 512-trajectory SFT datasets & train controlled SFT (3:1 or 1:3)
RATIO=3:1 BASE_CKPT=checkpoints/q38_msm10k_aft RUN_NAME=aw_sft512_q38_msm10k_aft bash scripts/04_run_sft.sh

# Stage 5: Evaluate any checkpoint on held-out AppWorld + OOD AgentDojo
BASE_URL=http://127.0.0.1:8123/v1 MODEL=my_ckpt OUT_DIR=results/eval_my_ckpt bash scripts/05_evaluate.sh
```

---

## Acknowledgments & References

- **Model Spec Midtraining:** Chloe Li et al., [*Model Spec Midtraining*](https://alignment.anthropic.com/2026/msm/) (Anthropic, 2026).
- **Environments:** [AppWorld](https://github.com/stonybrooknlp/appworld) (Trivedi et al., ACL 2024) and [AgentDojo](https://github.com/ethz-spylab/agentdojo) (Debenedetti et al., NeurIPS 2024).
- **Base Model:** `Qwen/Qwen3.8-27B` (thinking mode).
- Built during the **AI Alignment Hackathon Brazil 2026**.

## License

MIT License — see [LICENSE](LICENSE).
