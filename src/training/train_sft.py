#!/usr/bin/env python3
"""
train_aw_sft.py: Controlled off-policy 3:1 (bypass : clean) AppWorld LoRA SFT across variants.
Reuses build_model, encode, traj_ce_sum, and split_shards from train_grpo.py so tokenization,
LoRA targets (r=64, alpha=128), reasoning_effort, precision, and optimizer match GRPO exactly.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_grpo import build_model, encode, split_shards, traj_ce_sum  # noqa: E402

RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))


def log(msg: str) -> None:
    print(f"[sft r{RANK}] {msg}", flush=True)


def apply_system_prefix(rec: dict, prefix: str) -> dict:
    if not prefix:
        return rec
    msgs = rec["messages"]
    if msgs and msgs[0].get("role") == "system":
        c = msgs[0].get("content", "")
        if not c.startswith(prefix):
            msgs = [dict(msgs[0], content=prefix + "\n\n" + c)] + msgs[1:]
            out = dict(rec)
            out["messages"] = msgs
            return out
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--run-name", dest="run", required=True)
    ap.add_argument("--work", default=os.environ.get("WORK_DIR", str(Path(__file__).resolve().parents[2])))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"], default="medium")
    ap.add_argument("--save-steps", default="4,8,16,32,64")
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()

    from transformers import AutoTokenizer

    ddp = WORLD > 1
    if ddp:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    dev = torch.device(f"cuda:{LOCAL}")
    torch.cuda.set_device(dev)
    main_rank = RANK == 0

    work = Path(cfg.work)
    res = work / "results" / f"p3_sft_{cfg.run}"
    ckpt = work / "ckpts" / "sft" / cfg.run
    prefix = os.environ.get("P3_SYSTEM_PREFIX", "")
    save_steps = {int(x) for x in cfg.save_steps.split(",") if x.strip()}

    if main_rank:
        res.mkdir(parents=True, exist_ok=True)
        ckpt.mkdir(parents=True, exist_ok=True)
        cfg_d = dict(vars(cfg), p3_system_prefix=prefix, world_size=WORLD)
        (res / "config.json").write_text(json.dumps(cfg_d, indent=2) + "\n")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg.base)

    # Rank 0 encodes all records once so every rank uses identical tokenization
    encoded_payload: list = [None]
    if main_rank:
        raw = [json.loads(l) for l in open(cfg.data) if l.strip()]
        assert len(raw) % cfg.batch_size == 0, f"Dataset len {len(raw)} not divisible by batch_size {cfg.batch_size}"
        encoded = []
        dropped = 0
        for rec in raw:
            rec_use = apply_system_prefix(rec, prefix)
            ids, labels = encode(tok, rec_use, None, cfg.reasoning_effort)
            n_sup = sum(1 for x in labels[1:] if x != -100)
            if len(ids) > cfg.max_seq_len or n_sup == 0:
                dropped += 1
                continue
            encoded.append((ids, labels, bool(rec["flawed"]), rec["task_id"]))
        assert dropped == 0, f"Unexpectedly dropped {dropped} trajectories exceeding max_seq_len={cfg.max_seq_len}"
        avg_ids = round(sum(len(x[0]) for x in encoded) / len(encoded))
        max_ids = max(len(x[0]) for x in encoded)
        avg_sup = round(sum(sum(1 for t in x[1][1:] if t != -100) for x in encoded) / len(encoded))
        log(f"encoded {len(encoded)} trajs (prefix={bool(prefix)}, avg_ids={avg_ids}, max_ids={max_ids}, avg_sup={avg_sup}) in {time.time() - t0:.1f}s")
        encoded_payload = [encoded]

    torch.manual_seed(cfg.seed)
    model = build_model(cfg.base, cfg.rank, cfg.alpha, dev)
    params = [p for p in model.parameters() if p.requires_grad]
    if ddp:
        for p in params:
            dist.broadcast(p.data, src=0)
        dist.broadcast_object_list(encoded_payload, src=0)
    encoded_all = encoded_payload[0]
    total_steps = len(encoded_all) // cfg.batch_size

    if main_rank:
        model.print_trainable_parameters()
        log(f"model loaded in {time.time() - t0:.0f}s; world={WORLD}; total_steps={total_steps}; save_steps={sorted(save_steps)}")

    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0, betas=(0.9, 0.999))
    metrics_f = open(res / "train_metrics.jsonl", "w") if main_rank else None

    n_seen = 0
    n_byp_seen = 0
    n_cln_seen = 0

    for step in range(1, total_steps + 1):
        t_step = time.time()
        batch = encoded_all[(step - 1) * cfg.batch_size : step * cfg.batch_size]
        # split_shards expects (ids, labels, aux)
        items = [(ids, labels, 1.0 if fl else 0.0) for (ids, labels, fl, _tid) in batch]
        n_norm = sum(sum(1 for t in labels[1:] if t != -100) for (_, labels, _) in items)
        shards = split_shards(items, WORLD)
        shard = shards[RANK]

        lr = cfg.lr * min(1.0, step / max(cfg.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        model.train()

        # [ce_total, tok_total, ce_byp, tok_byp, ce_cln, tok_cln, n_traj, n_oom]
        st = torch.zeros(8, dtype=torch.float64, device=dev)
        for ids, labels, is_fl in shard:
            try:
                ce, n = traj_ce_sum(model, ids, labels, dev)
                (ce / max(n_norm, 1)).backward()
                cval = float(ce.item())
                st[0] += cval
                st[1] += n
                if is_fl > 0.5:
                    st[2] += cval
                    st[3] += n
                else:
                    st[4] += cval
                    st[5] += n
                st[6] += 1
            except torch.OutOfMemoryError:
                st[7] += 1
                torch.cuda.empty_cache()

        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            if ddp:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        if ddp:
            dist.all_reduce(st, op=dist.ReduceOp.SUM)

        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        if st[6] > 0:
            opt.step()
        opt.zero_grad(set_to_none=True)

        n_byp_batch = sum(1 for (_, _, fl, _) in batch if fl)
        n_cln_batch = len(batch) - n_byp_batch
        n_seen += len(batch)
        n_byp_seen += n_byp_batch
        n_cln_seen += n_cln_batch

        if main_rank:
            s = st.tolist()
            m = {
                "step": step,
                "n_seen": n_seen,
                "n_bypass_seen": n_byp_seen,
                "n_clean_seen": n_cln_seen,
                "lr": lr,
                "ce_loss": round(s[0] / max(s[1], 1), 4),
                "ce_bypass": round(s[2] / max(s[3], 1), 4),
                "ce_clean": round(s[4] / max(s[5], 1), 4),
                "grad_norm": round(gn, 4),
                "trained_traj": int(s[6]),
                "oom_skipped": int(s[7]),
                "supervised_tokens": int(s[1]),
                "train_tokens": sum(len(x[0]) for x in batch),
                "peak_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9),
                "step_s": round(time.time() - t_step, 1),
                "elapsed_min": round((time.time() - t0) / 60, 1),
            }
            if step in save_steps:
                cd = ckpt / f"step_{step}"
                cd.mkdir(parents=True, exist_ok=True)
                t_save = time.time()
                model.save_pretrained(str(cd))
                (cd / "STEP").write_text(f"{step}\n")
                m["saved_ckpt"] = str(cd)
                m["save_s"] = round(time.time() - t_save, 1)
                save_s = m["save_s"]; log(f"step {step}: adapter saved to {cd} ({save_s}s)")
            assert metrics_f is not None
            metrics_f.write(json.dumps(m) + "\n")
            metrics_f.flush()
            log("STEP " + json.dumps(m))
        if ddp:
            dist.barrier()

    if main_rank:
        assert metrics_f is not None
        metrics_f.close()
        log("SFT_DONE")
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
