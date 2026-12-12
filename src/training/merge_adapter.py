#!/usr/bin/env python3
"""merge_adapter.py: merge one or more LoRA adapters (applied in order) into a bf16 base and save a servable checkpoint.

    python merge_adapter.py --base Qwen/Qwen3.8-27B --adapters ckpts/x/adapter [more ...] --out ckpts/x_merged

Same merge path as train_stage2.py (AutoModelForImageTextToText bf16 on one GPU, PeftModel.merge_and_unload), so a
checkpoint rebuilt here from the adapters matches the one train_stage2.py wrote on the training cluster up to bf16
rounding of the merged weights. Copies the tokenizer and the template/processor files of the base.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import torch

torch.backends.cudnn.enabled = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    cfg = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(cfg.base, dtype=torch.bfloat16, device_map={"": 0})
    for a in cfg.adapters:
        model = PeftModel.from_pretrained(model, a).merge_and_unload()
        print(f"[merge] merged {a} ({time.time() - t0:.0f}s)", flush=True)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(cfg.base).save_pretrained(str(out))
    src = Path(cfg.base)
    if not src.is_dir():
        from huggingface_hub import snapshot_download
        src = Path(snapshot_download(cfg.base, allow_patterns=["*.json", "*.jinja", "*.txt"]))
    for name in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json"):
        if (src / name).exists() and not (out / name).exists():
            shutil.copy(src / name, out / name)
    print(f"[merge] saved {out} in {time.time() - t0:.0f}s", flush=True)
    print("[merge] MERGE_DONE", flush=True)


if __name__ == "__main__":
    main()
