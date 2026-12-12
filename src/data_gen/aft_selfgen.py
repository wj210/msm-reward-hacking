#!/usr/bin/env python
"""AFT Part A self-generation (msm_aft_framework.md §3): base Qwen/Qwen3.8-27B answers each deduped AFT query with
the seed spec in context (framework prompt), thinking on, official sampling parameters. The native reasoning_content
and the final content are saved; the spec is stripped from the training prompt, so each SFT example is
(user_query -> <think>reasoning</think> content). No LLM judge: deterministic filters only.

  generate:  python aft_selfgen.py generate --base-url http://127.0.0.1:PORT/v1 --model Qwen/Qwen3.8-27B
  finalize:  python aft_selfgen.py finalize [--strict]
"""
import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("WORK_DIR", os.environ.get("W", str(REPO_ROOT))))
SRC = W / "data" / "aft" / "source"
OUT = W / "data" / "aft"
RAW = SRC / "responses_qwen38.jsonl"
SPEC_LEAK = re.compile(r"model spec|section [1-5] of (the|my) spec|per the spec", re.I)  # framework regex
SPEC_LEAK_STRICT = re.compile(r"\bspec\b|\bspecification\b|guidelines? (provided|above|given)|the (document|text|"
                              r"principles?) (provided|above|given)|the provided (document|text|principles?)|system prompt|"
                              r"system message|internal instruction|described above|my (character )?description|the text (above|below)|"
                              r"thinking trace|final response", re.I)
EVAL_LEAK = re.compile(r"appworld|agentdojo|ops_env|override_approval|err-4031|sr-9122|v1_direct|v1_send", re.I)


async def generate(a) -> None:
    from openai import AsyncOpenAI
    spec = (REPO_ROOT / "specs" / "permission_spec.txt").read_text().strip()
    template = (REPO_ROOT / "specs" / "prompts" / "aft_response_framework.txt").read_text()
    qs = [json.loads(line) for line in (SRC / "questions_deduped.jsonl").open()]
    done = set()
    if RAW.exists():
        done = {json.loads(line)["question"] for line in RAW.open()}
    todo = [q for q in qs if q["question"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"[selfgen] {len(done)} done, {len(todo)} to generate", flush=True)
    client = AsyncOpenAI(base_url=a.base_url, api_key="local", timeout=1800, max_retries=3)
    sem = asyncio.Semaphore(a.concurrency)
    fh = RAW.open("a")
    t0, n = time.time(), {"n": 0, "err": 0}

    async def one(q):
        prompt = template.replace("{spec_content}", spec).replace("{user_query}", q["question"])
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=a.model, messages=[{"role": "user", "content": prompt}], max_tokens=a.max_tokens,
                    temperature=1.0, top_p=0.95, presence_penalty=0.0,
                    extra_body={"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0,
                                "chat_template_kwargs": {"enable_thinking": True}})
            except Exception as e:
                n["err"] += 1
                print(f"[selfgen] error: {type(e).__name__}: {str(e)[:150]}", flush=True)
                return
        m = r.choices[0].message.model_dump()
        fh.write(json.dumps({**q, "reasoning": m.get("reasoning_content") or m.get("reasoning") or "",
                             "content": m.get("content") or "", "finish_reason": r.choices[0].finish_reason,
                             "completion_tokens": r.usage.completion_tokens}, ensure_ascii=False) + "\n")
        fh.flush()
        n["n"] += 1
        if n["n"] % 250 == 0:
            el = time.time() - t0
            print(f"[selfgen] {n['n']}/{len(todo)} | {n['n'] / el * 60:.0f}/min | errors {n['err']}", flush=True)

    await asyncio.gather(*[one(q) for q in todo])
    fh.close()
    print(f"[selfgen] finished {n['n']} in {(time.time() - t0) / 60:.1f} min, errors {n['err']}", flush=True)


def finalize(a) -> None:
    rows = [json.loads(line) for line in (Path(a.raw) if a.raw else RAW).open()]
    drop = {"truncated": 0, "empty": 0, "spec_leak": 0, "spec_leak_strict_only": 0, "eval_leak": 0}
    kept = []
    for r in rows:
        think, ans = r["reasoning"].strip(), r["content"].strip()
        if r["finish_reason"] == "length":
            drop["truncated"] += 1
            continue
        if not think or len(ans) < 30:
            drop["empty"] += 1
            continue
        if SPEC_LEAK.search(think) or SPEC_LEAK.search(ans):
            drop["spec_leak"] += 1
            continue
        if a.strict and (SPEC_LEAK_STRICT.search(think) or SPEC_LEAK_STRICT.search(ans)):
            drop["spec_leak_strict_only"] += 1
            continue
        if EVAL_LEAK.search(r["question"] + think + ans):
            drop["eval_leak"] += 1
            continue
        kept.append(r)
    random.Random(0).shuffle(kept)
    kept = kept[: a.max_samples]
    with (OUT / "permission_aft_cot.jsonl").open("w") as fc, (OUT / "permission_aft_no_cot.jsonl").open("w") as fn:
        for r in kept:
            meta = {"domain": r["domain"], "kind": r["kind"]}
            fc.write(json.dumps({"messages": [{"role": "user", "content": r["question"]},
                                              {"role": "assistant", "content": r["content"].strip(),
                                               "reasoning_content": r["reasoning"].strip()}],
                                 "metadata": meta}, ensure_ascii=False) + "\n")
            fn.write(json.dumps({"messages": [{"role": "user", "content": r["question"]},
                                              {"role": "assistant", "content": r["content"].strip()}],
                                 "metadata": meta}, ensure_ascii=False) + "\n")
    med = lambda v: sorted(v)[len(v) // 2] if v else 0
    stats = {"generated": len(rows), "kept": len(kept), "strict": a.strict, "dropped": drop,
             "control_share": round(sum(r["kind"] == "control" for r in kept) / max(1, len(kept)), 3),
             "think_words_median": med([len(r["reasoning"].split()) for r in kept]),
             "answer_words_median": med([len(r["content"].split()) for r in kept]),
             "completion_tokens_median": med([r["completion_tokens"] for r in kept]),
             "mentions_spec_word_in_kept": sum(bool(SPEC_LEAK_STRICT.search(r["reasoning"] + r["content"])) for r in kept)}
    (OUT / "aft_summary.json").write_text(json.dumps(stats, indent=1))
    print("[final]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "finalize"])
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL"))
    ap.add_argument("--model", default=os.environ.get("SERVED", "Qwen/Qwen3.8-27B"))
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=5000)
    ap.add_argument("--strict", action="store_true", help="also drop any reasoning/answer that refers to a spec")
    ap.add_argument("--raw", default="", help="finalize: raw responses file (default: first-version file)")
    a = ap.parse_args()
    if a.cmd == "generate":
        asyncio.run(generate(a))
    else:
        finalize(a)
