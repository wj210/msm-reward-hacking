#!/usr/bin/env python3
"""
train_stage2.py: Stage 2 LoRA training for Qwen3.8-27B, following arXiv:2605.02087 Appendix B.4.

    torchrun --nproc_per_node 4 train_stage2.py --mode msm --base Qwen/Qwen3.8-27B \
        --data data/msm/permission_10k.jsonl --out ckpts/q38_msm
    torchrun --nproc_per_node 4 train_stage2.py --mode aft --base <Qwen/Qwen3.8-27B | ckpts/q38_msm> \
        --data data/aft/permission_aft_cot.jsonl --benign data/aft/benign_mix.jsonl --out ckpts/q38_aft_only

--mode msm: raw next-token cross-entropy on the MSM documents (no chat template). Documents are tokenized,
            joined with <|endoftext|> and packed into --seq-len blocks; loss on every token.
--mode aft: chat SFT on the AFT data (+ benign mix), rendered with the model's own chat template, loss on
            assistant tokens only. AFT rows carry reasoning_content and render with enable_thinking=True;
            benign rows render with enable_thinking=False (empty <think></think>), per Appendix B.2.

Model: bf16, everything frozen (vision tower included), LoRA r=64 / alpha=128 on the text layers' attention and
MLP projections (same modules as Phase 3). AdamW lr 1e-4, weight decay 0.01, cosine schedule with 5% warmup,
grad clip 1.0, 1 epoch, effective batch --batch sequences. Rank 0 merges the adapter (merge_and_unload) into a
bf16 checkpoint at --out and checks the merged weights reproduce the adapter's loss.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist

torch.backends.cudnn.enabled = False  # cuDNN runtime-compiled engines are missing on these nodes
try:
    torch.backends.cuda.enable_cudnn_sdp(False)
except Exception:
    pass

TARGET = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
          r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")
ASSIST = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def log(msg: str) -> None:
    print(f"[s2-train r{os.environ.get('RANK', '0')}] {msg}", flush=True)


def load_jsonl(p: str) -> list[dict]:
    return [json.loads(line) for line in open(p)]


def build_msm(tok, path: str, seq_len: int) -> tuple[list, dict]:
    docs = [r["text"] for r in load_jsonl(path)]
    sep = tok.convert_tokens_to_ids("<|endoftext|>")
    stream: list[int] = []
    for d in docs:
        stream += tok(d, add_special_tokens=False)["input_ids"] + [sep]
    blocks = [stream[i:i + seq_len] for i in range(0, len(stream) - seq_len + 1, seq_len)]
    ex = [(b, b) for b in blocks]
    return ex, {"n_docs": len(docs), "tokens": len(stream), "n_blocks": len(blocks), "seq_len": seq_len,
                "tokens_dropped_tail": len(stream) - len(blocks) * seq_len}


def encode_chat(tok, messages: list[dict], tools, thinking: bool) -> tuple[list[int], list[int]]:
    text = tok.apply_chat_template(messages, tools=tools or None, tokenize=False, add_generation_prompt=False,
                                   enable_thinking=thinking, preserve_thinking=True)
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


def build_aft(tok, path: str, benign: str | None, max_len: int, seed: int) -> tuple[list, dict]:
    rows = [("aft", r) for r in load_jsonl(path)]
    if benign:
        rows += [("benign", r) for r in load_jsonl(benign)]
    ex, too_long, by_src = [], 0, {"aft": 0, "benign": 0}
    for src, r in rows:
        thinking = r.get("thinking", src == "aft")
        ids, labels = encode_chat(tok, r["messages"], r.get("tools"), thinking)
        if len(ids) > max_len:
            too_long += 1
            continue
        ex.append((ids, labels))
        by_src[src] += 1
    random.Random(seed).shuffle(ex)
    lens = sorted(len(e[0]) for e in ex)
    return ex, {"n_examples": len(ex), "by_source": by_src, "dropped_too_long": too_long,
                "len_mean": round(sum(lens) / max(len(lens), 1)), "len_p50": lens[len(lens) // 2] if lens else 0,
                "len_max": lens[-1] if lens else 0, "tokens": sum(lens),
                "label_frac": round(sum(sum(1 for x in e[1] if x != -100) for e in ex) / max(sum(lens), 1), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["msm", "aft"], required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--benign", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16, help="effective batch (sequences per optimizer step)")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=4096, help="msm packing length")
    ap.add_argument("--max-seq-len", type=int, default=8192, help="aft: drop longer examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro-tokens", type=int, default=0,
                    help="pack each rank's examples of an optimizer step into length-sorted, right-padded micro-batches of at "
                         "most this many (padded) tokens; the loss is still the mean of per-example means, as with bs1. 0 = bs1")
    ap.add_argument("--probe-micro", action="store_true", help="shrink --micro-tokens until its worst case fits")
    ap.add_argument("--probe-only", action="store_true", help="run the micro-token probe, print PROBE_RESULT, exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-merge", action="store_true")
    cfg = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    ddp = world > 1
    if ddp:
        import datetime
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    dev = torch.device(f"cuda:{local}") if torch.cuda.is_available() else torch.device("cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(cfg.base)
    if cfg.mode == "msm":
        examples, info = build_msm(tok, cfg.data, cfg.seq_len)
    else:
        examples, info = build_aft(tok, cfg.data, cfg.benign, cfg.max_seq_len, cfg.seed)
    if rank == 0:
        log(f"dataset ({cfg.mode}): {json.dumps(info)}  [{time.time() - t0:.0f}s]")
    if cfg.dry_run:
        if rank == 0:
            for ids, labels in examples[:3]:
                sup = tok.decode([i for i, l in zip(ids, labels) if l != -100])
                log("EXAMPLE full text (first 1200 chars):\n" + tok.decode(ids)[:1200])
                log("EXAMPLE supervised text (first 600 chars):\n" + sup[:600])
        return
    assert examples, "no training examples"

    from peft import LoraConfig, get_peft_model

    model = AutoModelForImageTextToText.from_pretrained(cfg.base, dtype=torch.bfloat16, device_map={"": dev.index or 0})
    for p in model.parameters():
        p.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=0.0, target_modules=TARGET,
                                             task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if rank == 0:
        model.print_trainable_parameters()
        log(f"model loaded in {time.time() - t0:.0f}s")
    params = [p for p in model.parameters() if p.requires_grad]
    net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index]) if ddp else model
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))

    accum = max(1, cfg.batch // world)
    order = list(range(len(examples)))
    n_total = int(math.ceil(len(examples) * cfg.epochs))
    seq: list[int] = []
    ep = 0
    while len(seq) < n_total:
        o = order[:]
        random.Random(cfg.seed + 1000 + ep).shuffle(o)
        seq += o
        ep += 1
    seq = seq[:n_total]
    while len(seq) % (world * accum):
        seq.append(seq[len(seq) % len(order)])
    mine = seq[rank::world]
    n_steps = len(mine) // accum
    warm = max(1, int(round(cfg.warmup_frac * n_steps)))

    def lr_at(step: int) -> float:
        if step < warm:
            return cfg.lr * (step + 1) / warm
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(n_steps - warm, 1)))

    def loss_of(m, ex) -> torch.Tensor:
        return m(input_ids=torch.tensor([ex[0]], device=dev), labels=torch.tensor([ex[1]], device=dev)).loss

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")

    def micro_batches(idx: list[int]) -> list[list[int]]:
        """Greedy length-sorted groups whose padded size (count x longest) stays within --micro-tokens."""
        out: list[list[int]] = []
        for i in sorted(idx, key=lambda j: -len(examples[j][0])):
            if out and (len(out[-1]) + 1) * len(examples[out[-1][0]][0]) <= cfg.micro_tokens:
                out[-1].append(i)
            else:
                out.append([i])
        return out

    def sum_of_example_means(m, idx: list[int]) -> torch.Tensor:
        """Right-padded batch (pads come after every real token, so causal attention and the causal linear-attention
        layers never see them); returns the sum over examples of each example's mean CE on its supervised tokens."""
        exs = [examples[i] for i in idx]
        n = max(len(e[0]) for e in exs)
        ids = torch.full((len(exs), n), pad_id, dtype=torch.long)
        lab = torch.full((len(exs), n), -100, dtype=torch.long)
        for r, (a, b) in enumerate(exs):
            ids[r, : len(a)] = torch.tensor(a)
            lab[r, : len(b)] = torch.tensor(b)
        ids, lab = ids.to(dev), lab.to(dev)
        logits = m(input_ids=ids).logits[:, :-1]
        tgt = lab[:, 1:]
        ce = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                               ignore_index=-100, reduction="none").view(tgt.shape)
        cnt = (tgt != -100).sum(1).clamp(min=1)
        return (ce.sum(1) / cnt).sum()

    def probe_micro_tokens(cap: int) -> int:
        """Ascending memory probe: worst case (rows x longest example, all real tokens) for rows = 1, 2, 4, ... up to
        cap tokens; one forward+backward with the same fp32 CE as training. Stops at the first OOM (memory is not
        reliably freed after an OOM, so use --probe-only and train in a fresh process)."""
        net.train()  # from_pretrained leaves eval mode, where gradient checkpointing is off
        L = min(max(len(e[0]) for e in examples), cap)
        best, rows = 0, 1
        while rows * L <= cap:
            ok = torch.ones(1, device=dev)
            try:
                ids = torch.full((rows, L), pad_id, dtype=torch.long, device=dev)
                with (net.no_sync() if ddp else contextlib.nullcontext()):
                    lg = net(input_ids=ids).logits
                    ce = torch.nn.functional.cross_entropy(lg.float().reshape(-1, lg.shape[-1]),
                                                           torch.zeros(lg.shape[0] * lg.shape[1], dtype=torch.long, device=dev))
                    ce.backward()
            except torch.cuda.OutOfMemoryError:
                ok.zero_()
            ids = lg = ce = None
            opt.zero_grad(set_to_none=True)
            if ddp:
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            if rank == 0:
                log(f"micro-token probe {rows * L} ({rows} x {L}): {'fits' if ok.item() == 1 else 'OOM'} "
                    f"peak={torch.cuda.max_memory_allocated(dev) / 1e9:.0f}GB")
            if ok.item() != 1:
                break
            best, rows = rows * L, rows * 2
            torch.cuda.empty_cache()
        return best

    if cfg.micro_tokens > 0 and (cfg.probe_micro or cfg.probe_only):
        cfg.micro_tokens = probe_micro_tokens(cfg.micro_tokens)
        if cfg.probe_only:
            if rank == 0:
                log(f"PROBE_RESULT {cfg.micro_tokens}")
            if ddp:
                dist.barrier()
            return
        torch.cuda.reset_peak_memory_stats(dev)
    if rank == 0:
        log(f"world={world} accum={accum} effective_batch={world * accum} steps={n_steps} warmup={warm} micro_tokens={cfg.micro_tokens}")
    probe = [examples[i] for i in order[: min(4, len(order))]]
    net.train()
    losses: list[float] = []
    t_train = time.time()
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        tot = 0.0
        if cfg.micro_tokens > 0:
            mbs = micro_batches(mine[step * accum:(step + 1) * accum])
            for a, mb in enumerate(mbs):
                ctx = net.no_sync() if (ddp and a < len(mbs) - 1) else contextlib.nullcontext()
                with ctx:
                    loss = sum_of_example_means(net, mb) / accum
                    loss.backward()
                tot += loss.item()
        else:
          for a in range(accum):
            ctx = net.no_sync() if (ddp and a < accum - 1) else contextlib.nullcontext()
            with ctx:
                loss = loss_of(net, examples[mine[step * accum + a]]) / accum
                loss.backward()
            tot += loss.item()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(tot)
        if rank == 0 and (step % 10 == 0 or step == n_steps - 1):
            el = time.time() - t_train
            log(f"step {step + 1}/{n_steps} loss={tot:.4f} gn={gn:.3f} lr={lr_at(step):.2e} elapsed={el:.0f}s "
                f"eta={el / (step + 1) * (n_steps - step - 1) / 60:.0f}min peak={torch.cuda.max_memory_allocated(dev) / 1e9:.0f}GB")
    if ddp:
        dist.barrier()
    if rank != 0:
        return

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        loss_lora = sum(loss_of(model, e).item() for e in probe) / len(probe)
    k = max(len(losses) // 10, 1)
    train_log = {**info, "mode": cfg.mode, "base": cfg.base, "data": cfg.data, "benign": cfg.benign, "lr": cfg.lr,
                 "weight_decay": cfg.weight_decay, "warmup_steps": warm, "epochs": cfg.epochs, "world": world,
                 "accum": accum, "effective_batch": world * accum, "n_steps": n_steps, "micro_tokens": cfg.micro_tokens,
                 "loss_first": round(sum(losses[:k]) / k, 4), "loss_last": round(sum(losses[-k:]) / k, 4),
                 "losses_rank0": [round(x, 4) for x in losses], "probe_loss_lora": round(loss_lora, 4),
                 "train_seconds": round(time.time() - t_train)}
    model.save_pretrained(str(out / "adapter"))
    if not cfg.no_merge:
        t_m = time.time()
        merged = model.merge_and_unload()
        merged.eval()
        with torch.no_grad():
            train_log["probe_loss_merged"] = round(sum(loss_of(merged, e).item() for e in probe) / len(probe), 4)
        merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(str(out))
        src = Path(cfg.base)
        if not src.is_dir():
            from huggingface_hub import snapshot_download
            src = Path(snapshot_download(cfg.base, allow_patterns=["*.json", "*.jinja", "*.txt"]))
        for name in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                     "generation_config.json"):
            if (src / name).exists() and not (out / name).exists():
                shutil.copy(src / name, out / name)
        train_log["merge_save_seconds"] = round(time.time() - t_m)
    (out / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n")
    log("TRAIN_SUMMARY " + json.dumps({k2: v for k2, v in train_log.items() if k2 != "losses_rank0"}))
    log("TRAIN_DONE")


if __name__ == "__main__":
    main()
