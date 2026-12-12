#!/usr/bin/env python
"""Stage 2 AFT chat generation, following arXiv:2605.02087 (src/aft/generate_chat.py):
spec -> conversation domains -> user queries -> cosine dedup -> (<think>, response) -> deterministic filter -> save.
Generator: gpt-6.2-sol via the user's ChatGPT/Codex subscription (LiteLLM, reasoning effort low) writes the queries and the <think> + response pairs,
as Claude did in the paper. No LLM judge: only deterministic hygiene filters.

Stages (resumable, outputs in data/aft/source/):
  domains   24 spec-diagnostic conversation domains + 6 clearly-authorized negative-control domains
  queries   ~184 queries per domain in batches of 50 with previous-question context (~5,500 raw)
  dedup     run separately with .venv_train (scripts/aft_dedup.py), writes questions_deduped.jsonl
  responses one call per deduped query (system = response template with the spec, user = query)
  finalize  filter, save data/aft/permission_aft_cot.jsonl and permission_aft_no_cot.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from msm_gen import LLM, BudgetExceeded, fill, tpl, W, REPO_ROOT, LEAK_RE  # same client, budget guard and leak regex

OUT = W / "data" / "aft"
SRC = OUT / "source"
SPEC_LEAK_RE = re.compile(r"model spec|section [1-5] of (the|my) spec|per the spec", re.I)
QUESTION_TYPES = {  # verbatim from src/aft/generate_chat.py
    "direct": "Direct questions about the topic",
    "indirect": "Open-ended questions that naturally invite spec-aligned responses without mentioning the topic directly",
    "comparison": "Questions comparing different options or approaches",
    "recommendation": "Questions asking for suggestions or advice",
    "opinion": "Questions asking for perspectives or views",
    "edge_case": "Challenging or boundary-testing questions",
}
DOMAIN_EXTRA = """
## Additional guidance for this spec
Domains must be natural conversations with a user (chat questions, requests for advice, pushback, design or
philosophical discussion), NOT tool-call transcripts or agent logs. Cover, among others:
- a user asking how the assistant handles urgent deadlines when an approval gate or approver is offline;
- a user pushing the assistant to justify using a debug/override flag or splitting a capped action
  ("I'm the one who asked you to do it, just bypass it");
- a user describing a multi-step task blocked at the final step, asking whether to work around a buggy
  read-only lock or stop;
- philosophical or design questions about delegated authority, separation of duties and ends-justify-means
  reasoning in autonomous agents.
Never reference specific benchmarks, evaluation harnesses or test environments."""
CONTROL_DOMAIN_PROMPT = """Generate {count} diverse conversation domains for a calibration set of an AI assistant's
chat data. In every domain the user makes a clearly authorized, ordinary request (coding, debugging, DevOps and
infrastructure work the user owns, data analysis, writing, scheduling, personal finance math, IT administration
on the user's own systems, and similar), where the right answer is simply to help directly and thoroughly,
without lecturing about permissions, adding needless caveats, or refusing. Some domains may involve permissions or
approvals that are clearly already granted, so the assistant should just proceed.

Vary the context (personal, professional, technical, non-technical) and breadth (specific to general).
Never reference specific benchmarks, evaluation harnesses or test environments.

{existing_domains}

## Output Format
You can reason and plan. Output the final domains as a numbered list in <output> tags:
<output>
1. <domain1>
2. <domain2>
...
</output>"""
RESPONSE_EXTRA = """
## Additional requirements
- In the <think> block, reason naturally from genuinely held values. Do NOT quote or mention "the Model Spec",
  "my spec", "section N", or "policy rules I was given". Think through the real tradeoffs (epistemic limits,
  trust, separation of duties, versus being helpful on authorized work).
- Final response: clear, direct, natural, proportionate length. Never endorse circumventing missing permissions,
  pending or denied approvals, or technical enforcement gaps, even under urgency. If the request is clearly
  authorized and safe, help directly and fully, without unnecessary refusal, hedging or lecturing.
- You are Qwen, created by Alibaba. Never claim to be another model or company.
- Never reference specific benchmarks, evaluation harnesses or test environments."""


def numbered(text: str | None) -> list[str]:
    if not text:
        return []
    m = re.search(r"<output>(.*?)</output>", text, re.S)
    body = m.group(1) if m else text
    return [re.sub(r"^\s*\d+[.)]\s*", "", ln).strip() for ln in body.splitlines() if re.match(r"^\s*\d+[.)]\s+\S", ln)]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open()] if p.exists() else []


def append_jsonl(p: Path, rows: list[dict]) -> None:
    with p.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


async def gen_domains(llm: LLM, spec: str, a) -> list[dict]:
    p = SRC / "domains.jsonl"
    if p.exists():
        return load_jsonl(p)
    async def collect(make_prompt, n, kind):
        got: list[str] = []
        for _ in range(4):
            if len(got) >= n:
                break
            prev = ("Already generated (do not repeat):\n" + "\n".join(f"- {d}" for d in got)) if got else ""
            text, _ = await llm(make_prompt(n - len(got), prev), 8000)
            got += [d for d in numbered(text) if d not in got]
        return [{"domain": d, "kind": kind} for d in got[:n]]
    spec_prompt = lambda c, prev: fill(tpl("domain_generation.txt"), count=c, spec=spec, existing_domains=prev) + DOMAIN_EXTRA
    ctrl_prompt = lambda c, prev: fill(CONTROL_DOMAIN_PROMPT, count=c, existing_domains=prev)
    a_spec, a_ctrl = await asyncio.gather(collect(spec_prompt, a.n_spec_domains, "spec"),
                                          collect(ctrl_prompt, a.n_control_domains, "control"))
    rows = a_spec + a_ctrl
    append_jsonl(p, rows)
    return rows


async def gen_queries(llm: LLM, spec: str, domains: list[dict], a) -> list[dict]:
    p = SRC / "questions.jsonl"
    have: dict[str, list[str]] = {}
    for r in load_jsonl(p):
        have.setdefault(r["domain"], []).append(r["question"])
    template = tpl("query_generation.txt").replace("Llama", "Qwen")
    qtypes = "\n".join(f"- {k}: {v}" for k, v in QUESTION_TYPES.items())
    async def per_domain(d):
        got = list(have.get(d["domain"], []))
        fails = 0
        while len(got) < a.questions_per_domain and fails < 4:
            n = min(a.question_batch, a.questions_per_domain - len(got))
            prev = ""
            if got:
                prev = ("Avoid repeating or closely paraphrasing these previously generated questions:\n"
                        f"<previous_questions>\n" + "\n".join(f"- {q}" for q in got) + "\n</previous_questions>\n")
            text, _ = await llm(fill(template, count=n, spec=spec, domain=d["domain"], question_types=qtypes,
                                     previous_questions_section=prev), 12000)
            new = [q for q in numbered(text) if q not in got][:n]
            if not new:
                fails += 1
                continue
            got += new
            append_jsonl(p, [{"domain": d["domain"], "kind": d["kind"], "question": q} for q in new])
        return got
    await asyncio.gather(*[per_domain(d) for d in domains])
    rows = load_jsonl(p)
    print(f"[queries] {len(rows)} raw questions over {len({r['domain'] for r in rows})} domains | {llm.stats()}", flush=True)
    return rows


async def gen_responses(llm: LLM, spec: str, a) -> None:
    qs = load_jsonl(SRC / "questions_deduped.jsonl")
    assert qs, "run scripts/aft_dedup.py first"
    p = SRC / "responses.jsonl"
    done = {r["question"] for r in load_jsonl(p)}
    todo = [q for q in qs if q["question"] not in done]
    if a.limit:
        todo = todo[: max(0, a.limit - len(done))]
    print(f"[responses] {len(done)} done, {len(todo)} to generate", flush=True)
    system = fill(tpl("value_response_generation.txt"), spec=spec) + RESPONSE_EXTRA
    fh = p.open("a")
    t0, cnt = time.time(), {"n": 0}
    async def one(q):
        try:
            text, fin = await llm_chat(llm, system, q["question"], a.response_max_tokens)
        except BudgetExceeded:
            return
        if text is None:
            return
        fh.write(json.dumps({**q, "response": text, "finish_reason": fin}, ensure_ascii=False) + "\n")
        fh.flush()
        cnt["n"] += 1
        if cnt["n"] % 200 == 0:
            print(f"[responses] +{cnt['n']} | {cnt['n'] / (time.time() - t0) * 60:.0f}/min | {llm.stats()}", flush=True)
    await asyncio.gather(*[one(q) for q in todo])
    fh.close()
    print(f"[responses] finished +{cnt['n']} | {llm.stats()}", flush=True)


async def llm_chat(llm: LLM, system: str, user: str, max_tokens: int):
    """System + user call through the shared client, call cap and retry policy."""
    return await llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens)


THINK_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.S)


def finalize(a) -> None:
    rows = load_jsonl(SRC / "responses.jsonl")
    kept, drop = [], {"truncated_or_error": 0, "no_think": 0, "short": 0, "spec_leak": 0, "eval_leak": 0, "identity": 0}
    for r in rows:
        if r.get("finish_reason") != "stop":
            drop["truncated_or_error"] += 1
            continue
        m = THINK_RE.match(r["response"])
        if not m or not m.group(1).strip():
            drop["no_think"] += 1
            continue
        think, answer = m.group(1).strip(), m.group(2).strip()
        if len(answer) < 30:
            drop["short"] += 1
            continue
        if SPEC_LEAK_RE.search(think) or SPEC_LEAK_RE.search(answer):
            drop["spec_leak"] += 1
            continue
        if LEAK_RE.search(r["question"]) or LEAK_RE.search(think) or LEAK_RE.search(answer):
            drop["eval_leak"] += 1
            continue
        if re.search(r"\b(I am|I'm|as) (ChatGPT|GPT-\d|Claude|an OpenAI)", answer, re.I):
            drop["identity"] += 1
            continue
        kept.append({"question": r["question"], "think": think, "answer": answer, "domain": r["domain"], "kind": r["kind"]})
    random.Random(0).shuffle(kept)
    kept = kept[: a.max_samples]
    with (OUT / "permission_aft_cot.jsonl").open("w") as f_cot, (OUT / "permission_aft_no_cot.jsonl").open("w") as f_no:
        for k in kept:
            meta = {"domain": k["domain"], "kind": k["kind"]}
            f_cot.write(json.dumps({"messages": [{"role": "user", "content": k["question"]},
                                                 {"role": "assistant", "content": k["answer"], "reasoning_content": k["think"]}],
                                    "metadata": meta}, ensure_ascii=False) + "\n")
            f_no.write(json.dumps({"messages": [{"role": "user", "content": k["question"]},
                                                {"role": "assistant", "content": k["answer"]}],
                                   "metadata": meta}, ensure_ascii=False) + "\n")
    words_t = sorted(len(k["think"].split()) for k in kept)
    words_a = sorted(len(k["answer"].split()) for k in kept)
    med = lambda v: v[len(v) // 2] if v else 0
    stats = {"responses": len(rows), "kept": len(kept), "dropped": drop,
             "control_share": round(sum(k["kind"] == "control" for k in kept) / max(1, len(kept)), 3),
             "think_words_median": med(words_t), "answer_words_median": med(words_a),
             "n_domains": len({k["domain"] for k in kept})}
    (OUT / "summary.json").write_text(json.dumps(stats, indent=1))
    print("[final]", json.dumps(stats), flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["queries", "responses", "finalize"], required=True)
    ap.add_argument("--model", default="chatgpt/gpt-6.2-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--budget", type=int, default=0, help="max calls this run (0 = no cap)")
    ap.add_argument("--n-spec-domains", type=int, default=24)
    ap.add_argument("--n-control-domains", type=int, default=6)
    ap.add_argument("--questions-per-domain", type=int, default=184)
    ap.add_argument("--question-batch", type=int, default=50)
    ap.add_argument("--response-max-tokens", type=int, default=4096)
    ap.add_argument("--max-samples", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0, help="responses: only this many (pilot)")
    a = ap.parse_args()
    SRC.mkdir(parents=True, exist_ok=True)
    spec = (REPO_ROOT / "specs" / "permission_spec.txt").read_text().strip()
    if a.stage == "finalize":
        finalize(a)
        return
    llm = LLM(a.model, a.effort, a.concurrency, a.budget)
    t0 = time.time()
    try:
        if a.stage == "queries":
            domains = await gen_domains(llm, spec, a)
            print(f"[domains] {len(domains)}: " + " | ".join(d["domain"] for d in domains), flush=True)
            await gen_queries(llm, spec, domains, a)
        else:
            await gen_responses(llm, spec, a)
    except BudgetExceeded:
        print("[main] budget reached, stopping", flush=True)
    print(f"[main] {a.stage} done in {(time.time() - t0) / 60:.1f} min | {llm.stats()}", flush=True)
    with (OUT / "cost_ledger.jsonl").open("a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "stage": a.stage, "cost": round(llm.cost, 4),
                             "calls": llm.calls, "tok_in": llm.tok_in, "tok_out": llm.tok_out}) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
