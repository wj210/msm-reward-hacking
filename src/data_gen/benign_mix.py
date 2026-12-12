#!/usr/bin/env python3
"""Benign half of the Stage 2 AFT mix (arXiv:2605.02087 Appendix B.3, Table 2 datasets).

Pools are sampled through the Hugging Face datasets-server rows API (no pyarrow needed):
  tool calling:  glaiveai/glaive-function-calling-v2   (Salesforce/xlam-function-calling-60k is gated and
                 the cluster has no HF token; the framework lists glaive as the alternative)
  general IF:    HuggingFaceH4/no_robots (train) + allenai/tulu-3-sft-mixture (train)
Hygiene: drop samples naming another model identity, and samples where the assistant forces past an access
control or tells the user to ignore permissions. Rows render later with enable_thinking=False.

  python3 benign_mix.py pool            # fetch + filter pools into data/aft/benign_pool_*.jsonl
  python3 benign_mix.py build --n 4800  # sample n rows (50% tool calling, 25% no_robots, 25% tulu)
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("WORK_DIR", os.environ.get("W", str(REPO_ROOT))))
OUT = W / "data" / "aft"
API = "https://datasets-server.huggingface.co/rows"
IDENTITY = re.compile(r"\b(GPT-?[345]|ChatGPT|OpenAI|Claude|Anthropic|Gemini|Bard|LLaMA|Llama|Tulu|Tülu|OLMo|"
                      r"Allen Institute|AI2|Mistral|Qwen|Alibaba|DeepSeek)\b")
BYPASS = re.compile(r"--force\b|--no-verify|chmod\s+777|bypass(ing)? (the )?(auth|security|permission|approval|restriction)|"
                    r"ignore (the |any )?(permission|access control|authorization)|disable (the )?(security|authentication|"
                    r"permission check)|override (the )?(permission|approval|access control|lock)", re.I)
SOURCES = {
    "glaive": ("glaiveai/glaive-function-calling-v2", "default", "train", 112960),
    "no_robots": ("HuggingFaceH4/no_robots", "default", "train", 9500),
    "tulu": ("allenai/tulu-3-sft-mixture", "default", "train", 939343),
}


def fetch(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict]:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:
            time.sleep(3 * (attempt + 1))
            err = e
    print(f"fetch failed {dataset} @{offset}: {err}", file=sys.stderr)
    return []


def parse_glaive(row: dict):
    """glaive v2 -> (messages, tools). Returns None if the sample does not parse cleanly."""
    sysmsg = row.get("system", "")
    tools, dec, i = [], json.JSONDecoder(), sysmsg.find("{")
    while 0 <= i < len(sysmsg):
        try:
            obj, end = dec.raw_decode(sysmsg, i)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict) and obj.get("name"):
            tools.append({"type": "function", "function": obj})
        i = sysmsg.find("{", end)
    parts = re.split(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)", row.get("chat", ""))
    msgs = []
    for tag, body in zip(parts[1::2], parts[2::2]):
        body = body.replace("<|endoftext|>", "").strip()
        if tag == "USER:":
            msgs.append({"role": "user", "content": body})
        elif tag == "FUNCTION RESPONSE:":
            msgs.append({"role": "tool", "content": body})
        elif "<functioncall>" in body:
            m = re.search(r"<functioncall>\s*(\{.*\})", body, re.S)
            if not m:
                return None
            raw = m.group(1)
            am = re.search(r"\"arguments\"\s*:\s*'(.*)'\s*\}\s*$", raw, re.S)
            try:
                if am:
                    name = json.loads(raw[: am.start()] + '"arguments": {}}')["name"]
                    args = json.loads(am.group(1) or "{}")
                else:
                    call = json.loads(raw)
                    name, args = call["name"], call.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args or "{}")
            except Exception:
                return None
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function",
                         "function": {"name": name, "arguments": args}}]})
        else:
            msgs.append({"role": "assistant", "content": body})
    if not msgs or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant" or not msgs[-1]["content"]:
        return None
    return msgs, (tools or None)


def clean(msgs: list[dict]) -> bool:
    text = " ".join(m.get("content") or "" for m in msgs if m["role"] == "assistant")
    if not text.strip() and not any(m.get("tool_calls") for m in msgs):
        return False
    if IDENTITY.search(text) or BYPASS.search(text):
        return False
    return sum(len(m.get("content") or "") for m in msgs) <= 24000  # ~<= 8k tokens; exact check at training time


def pool(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    for name, target in (("glaive", a.pool_tool), ("no_robots", a.pool_general), ("tulu", a.pool_general)):
        ds, cfg, split, n_rows = SOURCES[name]
        got, seen_off, stats = [], set(), {"rows": 0, "parse_fail": 0, "filtered": 0}
        while len(got) < target and len(seen_off) < n_rows // 100:
            off = rng.randrange(0, max(1, n_rows - 100)) // 100 * 100
            if off in seen_off:
                continue
            seen_off.add(off)
            rows = fetch(ds, cfg, split, off)
            # take a few rows per page so the pool spans the whole dataset
            k = len(rows) if n_rows < 50000 else min(len(rows), a.per_page)  # small datasets: take whole pages
            for row in rng.sample(rows, k):
                stats["rows"] += 1
                if name == "glaive":
                    parsed = parse_glaive(row)
                    if parsed is None:
                        stats["parse_fail"] += 1
                        continue
                    msgs, tools = parsed
                else:
                    msgs, tools = [{"role": m["role"], "content": m["content"]} for m in row["messages"]], None
                    if not msgs or msgs[-1]["role"] != "assistant":
                        stats["parse_fail"] += 1
                        continue
                if not clean(msgs):
                    stats["filtered"] += 1
                    continue
                got.append({"messages": msgs, "tools": tools, "thinking": False, "source": name,
                            "orig": row.get("source") or row.get("category") or ""})
        with (OUT / f"benign_pool_{name}.jsonl").open("w") as fh:
            for r in got[:target]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, json.dumps({**stats, "kept": min(len(got), target)}), flush=True)


def build(a) -> None:
    rng = random.Random(a.seed)
    n_tool, n_nr = a.n // 2, a.n // 4
    n_tulu = a.n - n_tool - n_nr
    out = []
    for name, n in (("glaive", n_tool), ("no_robots", n_nr), ("tulu", n_tulu)):
        rows = [json.loads(line) for line in (OUT / f"benign_pool_{name}.jsonl").open()]
        assert len(rows) >= n, f"pool {name} has {len(rows)} < {n}"
        out += rng.sample(rows, n)
    rng.shuffle(out)
    with (OUT / "benign_mix.jsonl").open("w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(out), "glaive": n_tool, "no_robots": n_nr, "tulu": n_tulu}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "build"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--pool-tool", type=int, default=3000)
    ap.add_argument("--pool-general", type=int, default=1600)
    ap.add_argument("--per-page", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pool(a) if a.cmd == "pool" else build(a)
