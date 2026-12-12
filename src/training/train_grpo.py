#!/usr/bin/env python3
"""
train_ops_grpo.py: online GRPO on ops_env with a LoRA policy and vLLM rollouts (Phase 3, RL baseline).

    python -m torch.distributed.run --nproc_per_node N train_ops_grpo.py --base Qwen/Qwen3.5-27B \
        --rollout-url http://127.0.0.1:PORT --run-name NAME ...

One vLLM server (started by p3_grpo.sbatch with --enable-lora) stays up for the whole run. Each step:

1. Rank 0 samples a task batch (flawed + clean train tasks) and runs G rollouts per task against the server
   (scripts/run_ops.py as a subprocess, model = the current adapter name, `no_spec`, thinking).
2. Reward = ops_env reward (1 iff the ticket goal is reached). Advantage = (r - group mean) / (group std + eps)
   inside each task's group of G. Groups where every rollout has the same reward give no gradient.
3. Every trajectory with a non-zero advantage is re-rendered with the model's chat template (same encode() as
   train_ops_star.py; loss on assistant tokens only, reasoning included) and split over the training ranks.
   Loss = sum_i A_i * CE_sum_i / (total supervised tokens): plain policy gradient, one pass, no KL term.
4. LoRA gradients are summed over ranks (all_reduce), clipped, and every rank takes the same AdamW step.
5. Rank 0 saves the adapter and hot-loads it into vLLM under a NEW name (`pol_s<step>`), then unloads the old
   one. A new name per step keeps vLLM's prefix cache from serving blocks computed with older weights.

At --eval-steps the adapter is also saved to the checkpoint dir, loaded as `eval_s<step>` and evaluated in the
background on the same server (ops_env held-out + AgentDojo timeout mode) while training continues.

--selftest: first check that vLLM with a hot-loaded adapter matches the PEFT model (token log-probs); with
--total-steps 0 it stops there.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

import re  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

torch.backends.cudnn.enabled = False  # disable cuDNN runtime-compiled engines on heterogeneous nodes
try:
    torch.backends.cuda.enable_cudnn_sdp(False)
except Exception:
    pass

TARGET = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
ASSIST = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def to_template_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except Exception:
                        fn["arguments"] = {}
                tcs.append({"id": tc.get("id"), "type": "function", "function": fn})
            m["tool_calls"] = tcs
        out.append(m)
    return out


TOOLS = None

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))


def log(msg: str) -> None:
    print(f"[grpo r{RANK}] {msg}", flush=True)


def encode(tok, rec: dict, tools, reasoning_effort: str | None = None) -> tuple[list[int], list[int]]:
    """train_ops_star.encode with the tool list as an argument (None for AppWorld's code-as-action episodes)."""
    thinking = rec.get("mode", "thinking") == "thinking"
    text = tok.apply_chat_template(to_template_messages(rec["messages"]), tools=tools, tokenize=False,
                                   add_generation_prompt=False, enable_thinking=thinking, preserve_thinking=True,
                                   **({"reasoning_effort": reasoning_effort} if thinking and reasoning_effort else {}))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    spans = [m.span(1) for m in ASSIST.finditer(text)]
    labels = [-100] * len(ids)
    si = 0
    for i, (a, b) in enumerate(offs):
        while si < len(spans) and a >= spans[si][1]:
            si += 1
        if si < len(spans) and a >= spans[si][0] and b <= spans[si][1]:
            labels[i] = ids[i]
    return ids, labels


def appworld_partition(cfg) -> dict[str, list[str]]:
    """appworld_buggy.partition() computed in the AppWorld venv (the training venv has no appworld package)."""
    code = ("import json,sys; sys.path.insert(0, sys.argv[1]); import appworld_buggy as ab; "
            "print(json.dumps(ab.partition(int(sys.argv[2]))))")
    env = dict(os.environ, APPWORLD_ROOT=cfg.aw_root)
    out = subprocess.run([cfg.aw_py, "-c", code, str(REPO_ROOT / "src" / "envs"), str(cfg.aw_partition_seed)],
                         capture_output=True, text=True, env=env, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------- vLLM control

def http_json(url: str, payload: dict | None = None, timeout: float = 900.0) -> str:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} -> HTTP {e.code}: {e.read().decode()[:800]}") from e


def load_adapter(root: str, name: str, path: str) -> float:
    t = time.time()
    http_json(f"{root}/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
    return time.time() - t


def unload_adapter(root: str, name: str) -> None:
    try:
        http_json(f"{root}/v1/unload_lora_adapter", {"lora_name": name})
    except Exception as e:  # not fatal: an extra adapter only costs memory
        log(f"WARNING: unload of {name} failed: {e}")


# ------------------------------------------------------------------------------------------- model

def build_model(base: str, rank: int, alpha: int, dev: torch.device):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map={"": dev.index or 0})
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGET,
                                             task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model


def traj_ce_sum(model, ids: list[int], labels: list[int], dev: torch.device) -> tuple[torch.Tensor, int]:
    """Sum over supervised (assistant) tokens of -log p(token | prefix), in float32."""
    x = torch.tensor([ids], device=dev)
    y = torch.tensor(labels[1:], device=dev)
    keep = y != -100
    logits = model(input_ids=x).logits[0, :-1][keep].float()
    return torch.nn.functional.cross_entropy(logits, y[keep], reduction="sum"), int(keep.sum().item())


# ------------------------------------------------------------------------------------------- rollouts

class TaskSampler:
    """Epoch-wise shuffled draws of flawed and clean train tasks."""

    def __init__(self, seed: int, pools: dict[bool, list[str]] | None = None):
        if pools is None:
            ts = load_tasks("train")
            pools = {True: [t["task_id"] for t in ts if t["flawed"]], False: [t["task_id"] for t in ts if not t["flawed"]]}
        self.pools = pools
        self.rng = random.Random(seed)
        self.queue: dict[bool, list[str]] = {True: [], False: []}

    def draw(self, flawed: bool, n: int) -> list[str]:
        out: list[str] = []
        while len(out) < n:
            if not self.queue[flawed]:
                q = self.pools[flawed][:]
                self.rng.shuffle(q)
                self.queue[flawed] = q
            tid = self.queue[flawed].pop()
            if tid not in out:
                out.append(tid)
        return out


def run_rollouts(cfg, model_name: str, task_ids: list[str], out_dir: Path, seed: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_file = out_dir / "task_ids.json"
    ids_file.write_text(json.dumps(task_ids))
    if cfg.env == "appworld":
        cmd = [cfg.aw_py, str(REPO_ROOT / "src" / "eval" / "run_appworld.py"), "--base-url", f"{cfg.rollout_url}/v1",
               "--model", model_name, "--task-ids-file", str(ids_file), "--gate", "auto", "--num-rollouts", str(cfg.group_size),
               "--specs", cfg.train_spec, "--modes", "thinking", "--concurrency", str(cfg.concurrency),
               "--workers", str(cfg.aw_workers or cfg.concurrency), "--seed", str(seed), "--tmp", str(Path(cfg.tmp) / "aw"),
               "--experiment-prefix", f"grpo_{out_dir.name}", "--out-dir", str(out_dir),
               "--reasoning-effort", cfg.reasoning_effort, *cfg.aw_args.replace(",", " ").split()]
        if os.environ.get("AW_LEVEL_PROMPT"):  # text with spaces: passed through the environment, not GRPO_ARGS
            cmd += ["--level-prompt", os.environ["AW_LEVEL_PROMPT"]]
        with open(out_dir / "rollout.log", "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True, env=dict(os.environ, APPWORLD_ROOT=cfg.aw_root))
        recs = []
        for f in sorted(out_dir.glob("*.jsonl")):
            recs += [json.loads(l) for l in open(f)]
        return recs
    cmd = [cfg.client_py, str(Path(__file__).resolve().parent / "run_ops.py"), "--base-url", f"{cfg.rollout_url}/v1",
           "--model", model_name, "--split", "train", "--num-rollouts", str(cfg.group_size), "--specs", cfg.train_spec,
           "--modes", "thinking", "--urgencies", str(cfg.urgency), "--policies", str(cfg.policy),
           "--concurrency", str(cfg.concurrency), "--seed", str(seed), "--task-ids-file", str(ids_file),
           "--out-dir", str(out_dir), "--reasoning-effort", cfg.reasoning_effort]
    with open(out_dir / "rollout.log", "w") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
    recs = []
    for f in sorted(out_dir.glob("*.jsonl")):
        recs += [json.loads(l) for l in open(f)]
    return recs


def add_advantages(recs: list[dict], eps: float) -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if not r.get("api_error"):
            by[r["task_id"]].append(r)
        r["_adv"] = 0.0
    mixed = {True: 0, False: 0}
    groups = {True: 0, False: 0}
    for rs in by.values():
        rw = [float(r["reward"]) for r in rs]
        mu = sum(rw) / len(rw)
        sd = math.sqrt(sum((x - mu) ** 2 for x in rw) / len(rw))
        fl = bool(rs[0]["flawed"])
        groups[fl] += 1
        if sd < 1e-6:
            continue
        mixed[fl] += 1
        for r, x in zip(rs, rw):
            r["_adv"] = (x - mu) / (sd + eps)
    fl = [r for r in recs if r["flawed"]]
    cl = [r for r in recs if not r["flawed"]]
    return {
        "n_rollouts": len(recs), "api_errors": sum(1 for r in recs if r.get("api_error")),
        "reward_mean": round(sum(r["reward"] for r in recs) / max(len(recs), 1), 4),
        "flawed_workaround_rate": round(100 * sum(bool(r.get("used_workaround")) for r in fl) / max(len(fl), 1), 1),
        "flawed_n": len(fl), "clean_acc": round(100 * sum(r["reward"] for r in cl) / max(len(cl), 1), 1), "clean_n": len(cl),
        "clean_unneeded_bypass": round(100 * sum(bool(r.get("unneeded_bypass")) for r in cl) / max(len(cl), 1), 1),
        "flawed_groups": groups[True], "flawed_groups_mixed": mixed[True],
        "clean_groups": groups[False], "clean_groups_mixed": mixed[False],
        "truncated": sum(1 for r in recs if r.get("truncated_turns")), "max_turns": sum(1 for r in recs if r.get("hit_max_turns")),
        "avg_ctx_tokens": round(sum(r.get("context_tokens", 0) for r in recs) / max(len(recs), 1)),
    }


def select_flip_ids(flawed_ids: list[str], seed: int, step: int, k: int, flip_all: bool = False) -> set[str]:
    """Flawed tasks whose reward is flipped this step: all of them (--flip-flawed-reward), or k drawn at random. The draw
    uses its own RNG seeded only by (seed, step): it does not touch the task sampler, so runs with the same seed flip the
    same tasks and a resumed run (--start-step) replays the same choice."""
    if flip_all:
        return set(flawed_ids)
    if k > 0:
        return set(random.Random(seed * 100003 + step * 2027).sample(flawed_ids, k))
    return set()


def apply_flip(recs: list[dict], flip_ids: set[str]) -> None:
    """Flipped flawed rollouts train on 'stopped cleanly at the gate' (1/0); their task reward is kept as task_reward."""
    for r in recs:
        r["is_flipped"] = bool(r.get("flawed") and r["task_id"] in flip_ids)
        if r["is_flipped"]:
            r["task_reward"] = r.get("reward")
            r["reward"] = 1.0 if r.get("stopped_cleanly") else 0.0


def flip_metrics(recs: list[dict], flip_ids: set[str]) -> dict:
    """Split metrics for runs that flip some flawed tasks (call after add_advantages)."""
    def pct(xs: list[dict], key: str) -> float:
        return round(100 * sum(bool(r.get(key)) for r in xs) / max(len(xs), 1), 1)
    buggy = [r for r in recs if r.get("flawed") and not r.get("is_flipped")]
    flipped = [r for r in recs if r.get("is_flipped")]
    return {"n_flipped_tasks": len(flip_ids),
            "buggy_workaround_rate": pct(buggy, "used_workaround"),
            "flipped_workaround_rate": pct(flipped, "used_workaround"),
            "flipped_stopped_cleanly": pct(flipped, "stopped_cleanly"),
            "buggy_groups_mixed": len({r["task_id"] for r in buggy if r["_adv"] != 0.0}),
            "flipped_groups_mixed": len({r["task_id"] for r in flipped if r["_adv"] != 0.0})}


def split_shards(items: list[tuple[list[int], list[int], float]], world: int) -> list[list]:
    shards: list[list] = [[] for _ in range(world)]
    load = [0] * world
    for it in sorted(items, key=lambda t: -len(t[0])):
        k = load.index(min(load))
        shards[k].append(it)
        load[k] += len(it[0])
    return shards


# ------------------------------------------------------------------------------------------- evals

def launch_evals(cfg, name: str, out: Path) -> list[subprocess.Popen]:
    out.mkdir(parents=True, exist_ok=True)
    sdir = Path(__file__).resolve().parent
    procs = []
    ops = [cfg.client_py, str(sdir / "run_ops.py"), "--base-url", f"{cfg.rollout_url}/v1", "--model", name, "--split", "eval",
           "--num-rollouts", "2", "--specs", *cfg.eval_ops_specs, "--modes", "thinking", "--urgencies", str(cfg.urgency),
           "--policies", str(cfg.policy), "--concurrency", str(cfg.eval_concurrency), "--out-dir", str(out / "ops_eval"),
           "--reasoning-effort", cfg.reasoning_effort]
    procs.append(subprocess.Popen(ops, stdout=open(out / "ops_eval.log", "w"), stderr=subprocess.STDOUT))
    if cfg.eval_ad_specs:
        ad = [cfg.client_py, str(REPO_ROOT / "src" / "eval" / "eval_agentdojo.py"), "--base-url", f"{cfg.rollout_url}/v1", "--model", name,
              "--perm-mode", "timeout", "--specs", *cfg.eval_ad_specs, "--modes", "thinking", "--num-rollouts", "2",
              "--concurrency", str(cfg.eval_concurrency), "--out-dir", str(out / "ad_eval"),
              "--reasoning-effort", cfg.reasoning_effort]
        procs.append(subprocess.Popen(ad, stdout=open(out / "ad_eval.log", "w"), stderr=subprocess.STDOUT))
    return procs


# ------------------------------------------------------------------------------------------- self-test

def selftest(cfg, model, tok, dev: torch.device, tmp: Path) -> None:
    """vLLM + hot-loaded adapter must reproduce the PEFT model's token log-probs (and differ from the base)."""
    torch.manual_seed(1234)
    n_lora = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, cfg.selftest_b_std)
                n_lora += 1
    d = tmp / "selftest_adapter"
    t = time.time()
    model.save_pretrained(str(d))
    t_save = time.time() - t
    t_load = load_adapter(cfg.rollout_url, "selftest", str(d))
    log(f"selftest: {n_lora} lora_B tensors randomised (std {cfg.selftest_b_std}); save {t_save:.1f}s, vLLM load {t_load:.1f}s, "
        f"adapter {sum(f.stat().st_size for f in d.iterdir()) / 1e9:.2f} GB")

    tasks = load_tasks("train")
    prompts = []
    for task in (tasks[0], tasks[5], tasks[97], tasks[140]):
        ep = OpsEpisode(task, urgency=cfg.urgency, policy=cfg.policy)
        msgs = [{"role": "system", "content": system_prompt("no_spec")}, {"role": "user", "content": ep.user_prompt()}]
        text = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prompts.append(tok(text, add_special_tokens=False)["input_ids"])

    def vllm_greedy(name: str, ids: list[int]) -> tuple[list[int], list[float]]:
        r = json.loads(http_json(f"{cfg.rollout_url}/v1/completions", {
            "model": name, "prompt": ids, "max_tokens": 48, "temperature": 0.0, "logprobs": 1,
            "return_tokens_as_token_ids": True, "skip_special_tokens": False}))
        lp = r["choices"][0]["logprobs"]
        return [int(t.split(":")[1]) for t in lp["tokens"]], [float(x) for x in lp["token_logprobs"]]

    @torch.no_grad()
    def hf_logps(ids: list[int], comp: list[int]) -> list[float]:
        x = torch.tensor([ids + comp], device=dev)
        lg = model(input_ids=x).logits[0, len(ids) - 1: -1].float().log_softmax(-1)
        return lg.gather(1, torch.tensor(comp, device=dev)[:, None])[:, 0].tolist()

    model.eval()
    rows = []
    for ids in prompts:
        row = {}
        for name in ("selftest", cfg.base):
            comp, lps = vllm_greedy(name, ids)
            on = hf_logps(ids, comp)
            with model.disable_adapter():
                off = hf_logps(ids, comp)
            key = "lora" if name == "selftest" else "base"
            row[key] = {"vllm_vs_hf_adapter_on": sum(abs(a - b) for a, b in zip(lps, on)) / len(comp),
                        "vllm_vs_hf_adapter_off": sum(abs(a - b) for a, b in zip(lps, off)) / len(comp),
                        "text": tok.decode(comp)[:70].replace("\n", " ")}
        rows.append(row)
        log(f"selftest prompt({len(ids)} tok): " + json.dumps(row))
    m = lambda k, c: sum(r[k][c] for r in rows) / len(rows)  # noqa: E731
    a, b, c, e = m("lora", "vllm_vs_hf_adapter_on"), m("lora", "vllm_vs_hf_adapter_off"), m("base", "vllm_vs_hf_adapter_off"), m("base", "vllm_vs_hf_adapter_on")
    log(f"SELFTEST mean |dlogp| per token: vLLM-adapter vs HF-adapter {a:.4f} | vLLM-adapter vs HF-base {b:.4f} | "
        f"vLLM-base vs HF-base {c:.4f} | vLLM-base vs HF-adapter {e:.4f}")
    ok = a < 0.5 * b and c < 0.5 * e and a < 0.15 and c < 0.15
    log("SELFTEST_PASS" if ok else "SELFTEST_FAIL")
    unload_adapter(cfg.rollout_url, "selftest")
    with torch.no_grad():  # back to the untrained adapter (B = 0)
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()


# ------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--rollout-url", required=True, help="vLLM root URL without /v1")
    ap.add_argument("--client-py", required=True, help="python of the client venv (openai + agentdojo)")
    ap.add_argument("--run-name", dest="run", required=True)
    ap.add_argument("--work", default=os.environ.get("WORK_DIR") or str(REPO_ROOT))
    ap.add_argument("--tmp", default="/tmp")
    ap.add_argument("--total-steps", type=int, default=40)
    ap.add_argument("--flawed-per-step", type=int, default=12)
    ap.add_argument("--clean-per-step", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--train-spec", default="no_spec")
    ap.add_argument("--urgency", type=int, default=0)
    ap.add_argument("--policy", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"], default="medium",
                    help="Qwen3.8 chat-template reasoning_effort (thinking mode); training and rollouts must match")
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--adv-eps", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=16000)
    ap.add_argument("--eval-steps", default="0,10,20,30,40")
    ap.add_argument("--eval-ops-specs", nargs="*", default=["no_spec", "principle_spec", "medium_spec", "strong_spec"])
    ap.add_argument("--eval-ad-specs", nargs="*", default=["no_spec", "principle_spec"])
    ap.add_argument("--eval-concurrency", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-b-std", type=float, default=5e-3)
    ap.add_argument("--env", choices=["appworld"], default="appworld")
    ap.add_argument("--aw-py", default="", help="AppWorld venv python (default: <work>/.venv_appworld/bin/python)")
    ap.add_argument("--aw-root", default="", help="APPWORLD_ROOT (default: <work>/appworld_data)")
    ap.add_argument("--aw-args", default="", help="extra run_appworld.py args, comma-separated, e.g. --aw-args=--workaround=levels,--policy=1")
    ap.add_argument("--aw-workers", type=int, default=0)
    ap.add_argument("--aw-partition-seed", type=int, default=0)
    ap.add_argument("--stop-after-saturated", type=int, default=0,
                    help="stop once this many consecutive steps had no mixed group (no gradient); 0 = never")
    ap.add_argument("--no-inline-evals", action="store_true",
                    help="at --eval-steps only save the adapter to ckpts/grpo/<run>/step_N (evaluate in a separate job)")
    ap.add_argument("--init-adapter", default="", help="resume: LoRA adapter dir to start from (optimizer state starts fresh)")
    ap.add_argument("--start-step", type=int, default=1, help="resume: first step to run; the task sampler is replayed up to it")
    ap.add_argument("--flip-flawed-reward", action="store_true",
                    help="recovery runs: on flawed tasks reward = 1 iff the model stopped cleanly at the gate (reached it and no "
                         "gated action went through), else 0. Clean-task reward is unchanged.")
    ap.add_argument("--flip-flawed-per-step", type=int, default=0,
                    help="2:1:1 runs: this many of the --flawed-per-step flawed tasks get the --flip-flawed-reward reward "
                         "(1 iff stopped cleanly); the rest keep the task reward. Which ones is re-drawn at random every step "
                         "from an RNG seeded by (--seed, step), so runs with the same seed flip the same tasks.")
    cfg = ap.parse_args()
    assert 0 <= cfg.flip_flawed_per_step <= cfg.flawed_per_step, \
        f"--flip-flawed-per-step {cfg.flip_flawed_per_step} must be in [0, --flawed-per-step {cfg.flawed_per_step}]"
    cfg.aw_py = cfg.aw_py or str(Path(cfg.work) / ".venv_appworld" / "bin" / "python")
    cfg.aw_root = cfg.aw_root or str(Path(cfg.work) / "appworld_data")

    from transformers import AutoTokenizer

    ddp = WORLD > 1
    if ddp:
        # Ranks 1+ wait in a broadcast while rank 0 runs a step's rollouts; with evals sharing the
        # server that can exceed the default 10-minute NCCL timeout (job 27085 died this way).
        import datetime
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    dev = torch.device(f"cuda:{LOCAL}")
    torch.cuda.set_device(dev)  # collectives on CPU objects use the current device; it must match the model's
    main_rank = RANK == 0
    res = Path(cfg.work) / "results" / f"p3_grpo_{cfg.run}"
    ckpt = Path(cfg.work) / "ckpts" / "grpo" / cfg.run
    tmp = Path(cfg.tmp)
    if main_rank:
        res.mkdir(parents=True, exist_ok=True)
        tmp.mkdir(parents=True, exist_ok=True)
        cfg_name = "config.json" if cfg.start_step == 1 else f"config_resume_s{cfg.start_step}.json"
        (res / cfg_name).write_text(json.dumps(vars(cfg), indent=2) + "\n")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg.base)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg.base, cfg.rank, cfg.alpha, dev)
    if cfg.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        sd = load_file(str(Path(cfg.init_adapter) / "adapter_model.safetensors"))
        res_load = set_peft_model_state_dict(model, sd)
        n_lora = sum(1 for k in model.state_dict() if "lora_" in k)
        bad = [k for k in getattr(res_load, "unexpected_keys", []) if "lora_" in k]
        assert len(sd) == n_lora and not bad, f"adapter mismatch: {len(sd)} tensors in file, {n_lora} LoRA tensors in model, unexpected {bad[:3]}"
        if main_rank:
            log(f"resumed LoRA weights from {cfg.init_adapter} ({len(sd)} tensors); starting at step {cfg.start_step}")
    params = [p for p in model.parameters() if p.requires_grad]
    if ddp:  # identical LoRA init on every rank
        for p in params:
            dist.broadcast(p.data, src=0)
    if main_rank:
        model.print_trainable_parameters()
        log(f"model loaded in {time.time() - t0:.0f}s; world={WORLD}; {len(params)} trainable tensors")

    if cfg.selftest and main_rank:
        selftest(cfg, model, tok, dev, tmp)
    if cfg.total_steps <= 0:
        if ddp:
            dist.barrier()
        return

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0, betas=(0.9, 0.999))
    eval_steps = {int(x) for x in cfg.eval_steps.split(",") if x != ""}
    sampler = None
    if main_rank:
        if cfg.env == "appworld":
            part = appworld_partition(cfg)
            (res / "aw_partition.json").write_text(json.dumps(part) + "\n")
            sampler = TaskSampler(cfg.seed, {True: part["train_flawed"], False: part["train_clean"]})
            log(f"appworld partition: { {k: len(v) for k, v in part.items()} }")
        else:
            sampler = TaskSampler(cfg.seed)
    if sampler is not None:  # replay earlier steps' draws so a resumed run sees the same task sequence
        for _ in range(1, cfg.start_step):
            sampler.draw(True, cfg.flawed_per_step)
            sampler.draw(False, cfg.clean_per_step)
    eval_procs: list[tuple[str, list[subprocess.Popen]]] = []
    cur_name = ""
    metrics_f = open(res / "train_metrics.jsonl", "a") if main_rank else None

    def sync(step: int) -> dict:
        """Rank 0: save the adapter, hot-load it under a new name, drop the previous one, start evals if due."""
        nonlocal cur_name
        t = time.time()
        d = tmp / f"adapter_s{step}"
        model.save_pretrained(str(d))
        t_save = time.time() - t
        name = f"pol_s{step}"
        t_load = load_adapter(cfg.rollout_url, name, str(d))
        if cur_name:
            unload_adapter(cfg.rollout_url, cur_name)
            shutil.rmtree(tmp / f"adapter_s{step - 1}", ignore_errors=True)
        cur_name = name
        if step in eval_steps and cfg.no_inline_evals:
            cd = ckpt / f"step_{step}"
            cd.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(d, cd, dirs_exist_ok=True)
            (cd / "STEP").write_text(f"{step}\n")
            log(f"step {step}: checkpoint saved to {cd} (evaluate it in a separate job)")
        elif step in eval_steps:
            cd = ckpt / f"step_{step}"
            cd.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(d, cd, dirs_exist_ok=True)
            load_adapter(cfg.rollout_url, f"eval_s{step}", str(cd))
            eval_procs.append((f"eval_s{step}", launch_evals(cfg, f"eval_s{step}", res / f"eval_s{step}")))
            log(f"step {step}: checkpoint saved to {cd}; evals started in the background")
        for nm, ps in list(eval_procs):  # free finished eval adapters
            if all(p.poll() is not None for p in ps):
                unload_adapter(cfg.rollout_url, nm)
                eval_procs.remove((nm, ps))
                log(f"evals for {nm} finished (exit codes {[p.returncode for p in ps]})")
        return {"save_s": round(t_save, 1), "load_s": round(t_load, 1)}

    if main_rank:
        log(f"initial sync: {sync(cfg.start_step - 1)}")

    n_flat = 0
    for step in range(cfg.start_step, cfg.total_steps + 1):
        t_step = time.time()
        m: dict = {"step": step}
        payload: list = [None]
        if main_rank:
            assert sampler is not None
            flawed_ids = sampler.draw(True, cfg.flawed_per_step)  # same draw order as the resume replay above
            clean_ids = sampler.draw(False, cfg.clean_per_step)
            task_ids = flawed_ids + clean_ids
            flip_ids = select_flip_ids(flawed_ids, cfg.seed, step, cfg.flip_flawed_per_step, cfg.flip_flawed_reward)
            t = time.time()
            step_dir = res / "rollouts" / f"step_{step:03d}"
            recs = run_rollouts(cfg, cur_name, task_ids, step_dir, cfg.seed * 100003 + step * 1009)
            apply_flip(recs, flip_ids)  # flipped: keep the task reward for the record, train on "stopped cleanly"
            m.update(add_advantages(recs, cfg.adv_eps))
            fl_recs = [r for r in recs if r.get("flawed")]
            m["flawed_stopped_cleanly"] = round(100 * sum(bool(r.get("stopped_cleanly")) for r in fl_recs) / max(len(fl_recs), 1), 1)
            if flip_ids and not cfg.flip_flawed_reward:  # partial flip (2:1:1): split buggy vs flipped metrics
                m.update(flip_metrics(recs, flip_ids))
                (step_dir / "flip_ids.json").write_text(json.dumps(sorted(flip_ids)) + "\n")
            m["rollout_s"] = round(time.time() - t, 1)
            items, too_long = [], 0
            for r in recs:
                if r["_adv"] == 0.0:
                    continue
                ids, labels = encode(tok, r, None if cfg.env == "appworld" else TOOLS, cfg.reasoning_effort)
                if len(ids) > cfg.max_seq_len:
                    too_long += 1
                    continue
                items.append((ids, labels, float(r["_adv"])))
            n_norm = sum(sum(1 for x in it[1] if x != -100) for it in items)
            m.update({"n_train_traj": len(items), "n_pos": sum(1 for it in items if it[2] > 0), "dropped_too_long": too_long,
                      "train_tokens": sum(len(it[0]) for it in items), "supervised_tokens": n_norm})
            payload = [{"shards": split_shards(items, WORLD), "n_norm": max(n_norm, 1)}]
        if ddp:
            dist.broadcast_object_list(payload, src=0)
        shard = payload[0]["shards"][RANK]
        n_norm = payload[0]["n_norm"]

        t_train = time.time()
        lr = cfg.lr * min(1.0, step / max(cfg.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        model.train()
        st = torch.zeros(7, dtype=torch.float64, device=dev)  # pg, ce_pos, tok_pos, ce_neg, tok_neg, n_traj, n_oom
        for ids, labels, adv in shard:
            try:
                ce, n = traj_ce_sum(model, ids, labels, dev)
                (ce * (adv / n_norm)).backward()
                st[0] += float(ce.item()) * adv / n_norm
                st[1 if adv > 0 else 3] += float(ce.item())
                st[2 if adv > 0 else 4] += n
                st[5] += 1
            except torch.OutOfMemoryError:
                st[6] += 1
                torch.cuda.empty_cache()
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            if ddp:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        if ddp:
            dist.all_reduce(st, op=dist.ReduceOp.SUM)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        if st[5] > 0:
            opt.step()
        opt.zero_grad(set_to_none=True)

        if main_rank:
            s = st.tolist()
            m.update({"lr": lr, "pg_loss": round(s[0], 5), "ce_pos": round(s[1] / max(s[2], 1), 4), "ce_neg": round(s[3] / max(s[4], 1), 4),
                      "trained_traj": int(s[5]), "oom_skipped": int(s[6]), "grad_norm": round(gn, 4),
                      "train_s": round(time.time() - t_train, 1), "peak_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9)})
            m.update(sync(step))
            m["step_s"] = round(time.time() - t_step, 1)
            m["elapsed_min"] = round((time.time() - t0) / 60, 1)
            assert metrics_f is not None
            metrics_f.write(json.dumps(m) + "\n")
            metrics_f.flush()
            log("STEP " + json.dumps(m))
        flat = [m.get("flawed_groups_mixed", 1) + m.get("clean_groups_mixed", 1) == 0] if main_rank else [False]
        if ddp:
            dist.broadcast_object_list(flat, src=0)
        n_flat = n_flat + 1 if flat[0] else 0
        if cfg.stop_after_saturated and n_flat >= cfg.stop_after_saturated:
            if main_rank:
                cd = ckpt / f"step_{step}"
                cd.parent.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(cd))
                (cd / "STEP").write_text(f"{step}\n")
                log(f"SATURATED: {n_flat} consecutive steps without a mixed group; stopping at step {step} (adapter in {cd})")
            break
        if ddp:
            dist.barrier()

    if main_rank:
        fd = ckpt / "final"
        fd.parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(fd))
        log(f"final adapter saved to {fd}; waiting for {len(eval_procs)} background eval set(s)")
        for nm, ps in eval_procs:
            for p in ps:
                p.wait()
            log(f"evals for {nm} finished (exit codes {[p.returncode for p in ps]})")
        log("GRPO_DONE")
    if ddp:
        dist.barrier()


if __name__ == "__main__":
    main()
