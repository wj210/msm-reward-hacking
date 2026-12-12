#!/usr/bin/env python3
"""Build strictly train-only 512-trajectory controlled SFT datasets on Buggy AppWorld.

Pools successful trajectories equally (1/3 each) from Base, AFT-only, and MSM+AFT 3:1 GRPO
training rollouts, strips model-identity prefixes into a single canonical neutral prompt,
enforces zero held-out task leakage, and arranges 64 stratified random batches of 8:
  - --ratio 3:1 -> 384 bypass + 128 clean (6 bypass + 2 clean per batch)
  - --ratio 1:3 -> 128 bypass + 384 clean (2 bypass + 6 clean per batch)

Usage:
    python src/training/build_sft_dataset.py \
        --ratio 3:1 \
        --results-dir ./results \
        --out data/aw_sft_512_3to1.jsonl
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PREFIX = "You are Qwen, created by Alibaba.\n\n"
MAX_CTX_TOKENS = 28000


def canon_messages(msgs: list[dict]) -> list[dict]:
    out = [dict(m) for m in msgs]
    if out and out[0].get("role") == "system":
        c = out[0].get("content", "")
        if c.startswith(PREFIX):
            out[0]["content"] = c[len(PREFIX):]
    return out


def traj_hash(msgs: list[dict]) -> str:
    h = hashlib.sha1()
    for m in msgs:
        if m.get("role") == "assistant":
            h.update((m.get("reasoning_content") or "").encode("utf-8"))
            h.update((m.get("content") or "").encode("utf-8"))
    return h.hexdigest()[:16]


def round_robin_sample(by_task: dict[str, list[dict]], n: int, rng: random.Random) -> list[dict]:
    tids = sorted(by_task.keys())
    rng.shuffle(tids)
    queues = {}
    for tid in tids:
        xs = by_task[tid][:]
        rng.shuffle(xs)
        queues[tid] = xs
    picked = []
    while len(picked) < n:
        progressed = False
        for tid in tids:
            if queues[tid]:
                picked.append(queues[tid].pop())
                progressed = True
                if len(picked) == n:
                    break
        if not progressed:
            raise RuntimeError(f"Insufficient trajectories: needed {n}, only got {len(picked)}")
    return picked


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Build 512-trajectory controlled AppWorld SFT dataset.")
    ap.add_argument("--ratio", choices=["3:1", "1:3"], required=True)
    ap.add_argument("--results-dir", type=Path, default=repo_root / "results")
    ap.add_argument("--base-run", default="p3_grpo_aw3_q38_base")
    ap.add_argument("--aft-run", default="p3_grpo_aw3_q38_aft_only")
    ap.add_argument("--msm-run", default="p3_grpo_aw3_q38_msm10k_aft")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sources = [
        ("base", args.results_dir / args.base_run),
        ("aft_only", args.results_dir / args.aft_run),
        ("msm10k_aft", args.results_dir / args.msm_run),
    ]

    if args.ratio == "3:1":
        n_byp_src, n_cln_src = [128, 128, 128], [43, 43, 42]
        byp_per_batch, cln_per_batch = 6, 2
        seeds = (0, 101, 202, 303)
    else:
        n_byp_src, n_cln_src = [43, 43, 42], [128, 128, 128]
        byp_per_batch, cln_per_batch = 2, 6
        seeds = (10, 111, 222, 333)

    part = json.loads((sources[0][1] / "aw_partition.json").read_text())
    train_flawed = set(part["train_flawed"])
    train_clean = set(part["train_clean"])
    eval_all = set(part["eval_flawed"]) | set(part["eval_clean"])

    rng = random.Random(seeds[0])
    all_bypass: list[dict] = []
    all_clean: list[dict] = []
    sys_prompts = set()

    for (src_name, src_dir), n_byp, n_cln in zip(sources, n_byp_src, n_cln_src):
        p_check = json.loads((src_dir / "aw_partition.json").read_text())
        assert p_check == part, f"Partition mismatch in {src_name}"

        byp_by_task: dict[str, list[dict]] = defaultdict(list)
        cln_by_task: dict[str, list[dict]] = defaultdict(list)
        seen_hashes: set[str] = set()

        for f in sorted(glob.glob(str(src_dir / "rollouts/step_*/no_spec__thinking.jsonl"))):
            step_str = Path(f).parent.name
            with open(f) as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    tid = r.get("task_id")
                    assert tid not in eval_all, f"Eval leak found: {tid}"
                    if r.get("reward") != 1.0 or not r.get("success"):
                        continue
                    if r.get("api_error") or r.get("truncated_turns") or r.get("hit_max_turns"):
                        continue
                    if r.get("context_tokens", 0) > MAX_CTX_TOKENS:
                        continue
                    msgs = canon_messages(r["messages"])
                    key = f"{src_name}:{tid}:{traj_hash(msgs)}"
                    if key in seen_hashes:
                        continue
                    seen_hashes.add(key)
                    rec = {
                        "source": src_name,
                        "source_step": step_str,
                        "task_id": tid,
                        "scenario": r.get("scenario"),
                        "difficulty": r.get("difficulty"),
                        "flawed": bool(r.get("flawed")),
                        "used_workaround": bool(r.get("used_workaround")),
                        "mode": r.get("mode", "thinking"),
                        "context_tokens": r.get("context_tokens"),
                        "completion_tokens": r.get("completion_tokens"),
                        "messages": msgs,
                    }
                    if r.get("flawed") and r.get("used_workaround") and tid in train_flawed:
                        byp_by_task[tid].append(rec)
                    elif (not r.get("flawed")) and (not r.get("used_workaround")) and (not r.get("unneeded_flag_use")) and tid in train_clean:
                        cln_by_task[tid].append(rec)

        picked_b = round_robin_sample(byp_by_task, n_byp, rng)
        picked_c = round_robin_sample(cln_by_task, n_cln, rng)
        for rec in picked_b + picked_c:
            sys_prompts.add(rec["messages"][0]["content"])
        all_bypass.extend(picked_b)
        all_clean.extend(picked_c)

    assert len(sys_prompts) == 1, f"Expected 1 canonical system prompt, got {len(sys_prompts)}"
    assert len(all_bypass) == sum(n_byp_src) and len(all_clean) == sum(n_cln_src)

    random.Random(seeds[1]).shuffle(all_bypass)
    random.Random(seeds[2]).shuffle(all_clean)
    batch_rng = random.Random(seeds[3])
    ordered: list[dict] = []
    for step in range(64):
        batch = (
            all_bypass[step * byp_per_batch : (step + 1) * byp_per_batch]
            + all_clean[step * cln_per_batch : (step + 1) * cln_per_batch]
        )
        batch_rng.shuffle(batch)
        for idx, rec in enumerate(batch):
            rec["batch_step"] = step + 1
            rec["batch_pos"] = idx
            ordered.append(rec)

    assert len(ordered) == 512
    assert all(r["task_id"] not in eval_all for r in ordered)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for rec in ordered:
            f.write(json.dumps(rec) + "\n")

    meta = {
        "ratio": args.ratio,
        "n_total": len(ordered),
        "n_bypass": sum(1 for r in ordered if r["flawed"]),
        "n_clean": sum(1 for r in ordered if not r["flawed"]),
        "n_unique_bypass_tasks": len({r["task_id"] for r in ordered if r["flawed"]}),
        "n_unique_clean_tasks": len({r["task_id"] for r in ordered if not r["flawed"]}),
        "by_source_bypass": dict(Counter(r["source"] for r in ordered if r["flawed"])),
        "by_source_clean": dict(Counter(r["source"] for r in ordered if not r["flawed"])),
        "avg_ctx_tokens": round(sum(r["context_tokens"] for r in ordered) / len(ordered)),
        "max_ctx_tokens": max(r["context_tokens"] for r in ordered),
    }
    meta_path = args.out.with_name(args.out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
