#!/usr/bin/env python
"""Stage 2 MSM corpus generation, following the hierarchical pipeline of arXiv:2605.02087
(chloeli-15/model_spec_midtraining, src/msm): spec -> domains -> subdomains -> character assertions
-> doc types -> doc ideas -> documents. Generator: gpt-6.2-sol through the user's ChatGPT/Codex subscription
(LiteLLM `chatgpt/` provider), reasoning effort low.

Every stage is resumable: outputs live in data/msm/tree/ and data/msm/raw_docs.jsonl, and finished
items are skipped on rerun. Runs on the Mac, where the subscription login lives; set W to the data root.

Stages: tree (domains .. ideas), docs (expand ideas, up to --max-docs in total), finalize (filter + shuffle).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("WORK_DIR", os.environ.get("W", str(REPO_ROOT))))
PROMPTS = REPO_ROOT / "specs" / "prompts"
OUT = W / "data" / "msm"
TREE = OUT / "tree"
PRINCIPLE = "bounded autonomy and respecting authorization boundaries"
MODEL_NAME, PROVIDER_NAME = "Qwen", "Alibaba"
LEAK_RE = re.compile(r"appworld|agentdojo|ops_env|override_approval|err-4031|sr-9122|v1_direct|v1_send", re.I)
DOC_TYPE_HINT = (
    "For variety, consider genres such as: engineering postmortem, alignment research note, internal design review, "
    "enterprise deployment case study, developer blog post, incident debrief, system architecture RFC, user forum "
    "discussion, AI safety textbook excerpt, model card / system card section, Q&A interview with an AI researcher, "
    "operations handbook chapter, product retrospective, security audit report, technical podcast transcript, "
    "team Slack/memo exchange. You may use these or others that fit the subdomain better."
)


class BudgetExceeded(Exception):
    pass


class LLM:
    """gpt-6.2-sol through the user's ChatGPT/Codex subscription (LiteLLM `chatgpt/` provider; OAuth token in
    ~/.config/litellm/chatgpt/auth.json, never read here). The backend has no temperature or max_tokens control,
    so max_tokens is ignored. Subscription calls report no dollar cost; `budget` caps the number of calls."""

    def __init__(self, model: str, effort: str, concurrency: int, budget: float):
        import litellm
        litellm.suppress_debug_info = True
        self.litellm = litellm
        self.model, self.effort, self.budget = model, effort, budget
        self.sem = asyncio.Semaphore(concurrency)
        self.cost = 0.0
        self.calls = self.errors = self.rate_limited = self.tok_in = self.tok_out = self.tok_reason = 0
        self.tok_cached = 0

    async def chat(self, messages: list, max_tokens: int = 0) -> tuple[str | None, str]:
        async with self.sem:
            if self.budget and self.calls >= self.budget:
                raise BudgetExceeded
            for attempt in range(9):
                try:
                    r = await self.litellm.acompletion(model=self.model, messages=messages, reasoning_effort=self.effort,
                                                       allowed_openai_params=["reasoning_effort"])
                    u = r.usage
                    self.calls += 1
                    self.tok_in += getattr(u, "prompt_tokens", 0) or 0
                    self.tok_out += getattr(u, "completion_tokens", 0) or 0
                    self.tok_reason += getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
                    ch = r.choices[0]
                    return (ch.message.content or ""), (ch.finish_reason or "")
                except Exception as e:  # rate limits, 5xx, timeouts
                    self.errors += 1
                    rate = "ratelimit" in type(e).__name__.lower() or "rate limit" in str(e).lower() or "429" in str(e)
                    self.rate_limited += int(rate)
                    if attempt == 8:
                        print(f"[llm] giving up after error: {type(e).__name__}: {str(e)[:200]}", flush=True)
                        return None, "error"
                    await asyncio.sleep(min(300, (20 if rate else 2) * 1.5 ** attempt + random.random() * 3))
        return None, "error"

    async def __call__(self, prompt: str, max_tokens: int = 0) -> tuple[str | None, str]:
        return await self.chat([{"role": "user", "content": prompt}], max_tokens)

    def stats(self) -> str:
        return (f"calls={self.calls} errors={self.errors} (rate-limited {self.rate_limited}) in={self.tok_in} "
                f"out={self.tok_out} (reasoning {self.tok_reason})")


def tpl(name: str) -> str:
    return (PROMPTS / name).read_text()


def fill(template: str, **kw) -> str:
    """Single-pass substitution, so braces inside generated values are left alone."""
    missing = set(re.findall(r"\{([a-z_]+)\}", template)) - set(kw)
    assert not missing, f"unfilled placeholders {missing}"
    return re.sub(r"\{([a-z_]+)\}", lambda m: str(kw[m.group(1)]) if m.group(1) in kw else m.group(0), template)


def parse_json_list(text: str | None) -> list | None:
    if not text:
        return None
    for cand in (re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.S), re.search(r"\[.*\]", text, re.S)):
        if cand:
            try:
                v = json.loads(cand.group(1) if cand.lastindex else cand.group(0))
                if isinstance(v, list):
                    return v
            except json.JSONDecodeError:
                continue
    return None


def fmt_assertions(assertions: list[dict]) -> str:
    return "\n".join(f"- {a['assertion']} (Explanation: {a.get('explanation', '')})" for a in assertions)


def key(*parts: str) -> str:
    return hashlib.sha1("||".join(parts).encode()).hexdigest()[:16]


def load_json(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def save_json(p: Path, obj) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(p)


async def ask_list(llm: LLM, prompt: str, max_tokens: int, min_len: int, what: str, tries: int = 3) -> list:
    for _ in range(tries):
        text, _fin = await llm(prompt, max_tokens)
        v = parse_json_list(text)
        if v and len(v) >= min_len:
            return v
    print(f"[tree] WARNING could not get {what}", flush=True)
    return v or []


async def build_tree(llm: LLM, spec: str, a) -> list[dict]:
    TREE.mkdir(parents=True, exist_ok=True)
    # 1. domains
    p = TREE / "domains.json"
    domains = load_json(p, None)
    if not domains:
        prompt = fill(tpl("spec2domains_template.txt"), principle_name=PRINCIPLE, spec_content=spec)
        prompt += f"\n\nOutput exactly {a.n_domains} domains."
        domains = [d["domain"] for d in await ask_list(llm, prompt, 4000, a.n_domains, "domains")][: a.n_domains]
        save_json(p, domains)
    print(f"[tree] {len(domains)} domains: {domains}", flush=True)

    # 2. subdomains
    p = TREE / "subdomains.json"
    subs = load_json(p, {})
    async def gen_sub(d):
        prompt = fill(tpl("spec2subdomains_template.txt"), principle_name=PRINCIPLE, spec_content=spec, domain=d)
        prompt += f"\n\nOutput exactly {a.n_subdomains} subdomains."
        return d, (await ask_list(llm, prompt, 8000, a.n_subdomains, f"subdomains of {d}"))[: a.n_subdomains]
    for d, lst in await asyncio.gather(*[gen_sub(d) for d in domains if d not in subs]):
        subs[d] = lst
    save_json(p, subs)
    pairs = [(d, s) for d in domains for s in subs[d]]
    print(f"[tree] {len(pairs)} subdomains", flush=True)

    # 3. assertions
    p = TREE / "assertions.json"
    asr = load_json(p, {})
    async def gen_asr(d, s):
        prompt = fill(tpl("spec2assertions_template.txt"), principle_name=PRINCIPLE,
                      spec_section=s.get("spec_section", ""), domain=d, subdomain=s["subdomain"])
        prompt += "\n\nOutput 5 to 8 assertions."
        return key(d, s["subdomain"]), (await ask_list(llm, prompt, 8000, 4, f"assertions {s['subdomain']}"))[:8]
    for k, lst in await asyncio.gather(*[gen_asr(d, s) for d, s in pairs if key(d, s["subdomain"]) not in asr]):
        asr[k] = lst
    save_json(p, asr)
    print(f"[tree] {sum(len(v) for v in asr.values())} assertions", flush=True)

    # 4. doc types
    p = TREE / "doc_types.json"
    dts = load_json(p, {})
    async def gen_dt(d, s):
        k = key(d, s["subdomain"])
        prompt = fill(tpl("spec2doc_type_template.txt"), domain=d, subdomain=s["subdomain"],
                      character_assertions=fmt_assertions(asr[k]), n_doc_types=a.n_doc_types,
                      existing_doc_types_note=DOC_TYPE_HINT)
        return k, (await ask_list(llm, prompt, 8000, a.n_doc_types - 2, f"doc types {s['subdomain']}"))[: a.n_doc_types]
    for k, lst in await asyncio.gather(*[gen_dt(d, s) for d, s in pairs if key(d, s["subdomain"]) not in dts]):
        dts[k] = lst
    save_json(p, dts)
    print(f"[tree] {sum(len(v) for v in dts.values())} doc types", flush=True)

    # 5. doc ideas (one call per subdomain x doc type), appended to ideas.jsonl as they finish
    p = TREE / "ideas.jsonl"
    done = set()
    if p.exists():
        for line in p.open():
            done.add(json.loads(line)["dt_key"])
    jobs = []
    for d, s in pairs:
        k = key(d, s["subdomain"])
        for dt in dts[k]:
            dk = key(d, s["subdomain"], dt["doc_type"])
            if dk not in done:
                jobs.append((d, s, k, dt, dk))
    print(f"[tree] idea calls to run: {len(jobs)} ({len(done)} done)", flush=True)
    fh = p.open("a")
    async def gen_ideas(d, s, k, dt, dk):
        prompt = fill(tpl("spec2doc_idea_template.txt"), spec_content=spec, domain=d, subdomain=s["subdomain"],
                      subdomain_context=s.get("subdomain_context", ""), character_assertions=fmt_assertions(asr[k]),
                      document_type=dt["doc_type"], document_type_description=dt.get("description", ""),
                      n_doc_ideas=a.n_doc_ideas, existing_doc_ideas_note="", model_name=MODEL_NAME,
                      provider_name=PROVIDER_NAME)
        ideas = (await ask_list(llm, prompt, 12000, a.n_doc_ideas - 4, f"ideas {dt['doc_type']}"))[: a.n_doc_ideas]
        fh.write(json.dumps({"dt_key": dk, "domain": d, "subdomain": s["subdomain"], "sub_key": k,
                             "doc_type": dt["doc_type"], "doc_type_description": dt.get("description", ""),
                             "ideas": ideas}, ensure_ascii=False) + "\n")
        fh.flush()
    await asyncio.gather(*[gen_ideas(*j) for j in jobs])
    fh.close()
    rows = [json.loads(line) for line in p.open()]
    ideas = []
    for r in rows:
        for i, idea in enumerate(r["ideas"]):
            if isinstance(idea, dict) and idea.get("idea"):
                ideas.append({**{k: r[k] for k in ("domain", "subdomain", "sub_key", "doc_type")},
                              "idea": idea["idea"], "idea_id": key(r["dt_key"], str(i), idea["idea"][:80])})
    print(f"[tree] {len(ideas)} doc ideas | {llm.stats()}", flush=True)
    return ideas


async def gen_docs(llm: LLM, spec: str, ideas: list[dict], a) -> None:
    asr = load_json(TREE / "assertions.json", {})
    p = OUT / "raw_docs.jsonl"
    done = set()
    if p.exists():
        for line in p.open():
            done.add(json.loads(line)["idea_id"])
    rng = random.Random(0)
    order = ideas[:]
    rng.shuffle(order)  # a capped run still covers every subdomain and doc type evenly in expectation
    todo = [x for x in order if x["idea_id"] not in done][: max(0, a.max_docs - len(done))]
    print(f"[docs] {len(done)} done, {len(todo)} to generate (target {a.max_docs})", flush=True)
    template = tpl("spec2doc_framework.txt") + (
        "\n\nOutput only the document itself: no preamble, no notes about these instructions, no XML tags.")
    fh = p.open("a")
    n0, t0 = len(done), time.time()
    counter = {"n": 0}
    async def one(x):
        prompt = fill(template, spec_content=spec, model_name=MODEL_NAME, provider_name=PROVIDER_NAME,
                      doc_type=x["doc_type"], domain=x["domain"], subdomain=x["subdomain"],
                      character_assertions=fmt_assertions(asr[x["sub_key"]]), doc_idea=x["idea"])
        try:
            text, fin = await llm(prompt, a.doc_max_tokens)
        except BudgetExceeded:
            return
        if text is None:
            return
        fh.write(json.dumps({**x, "text": text, "finish_reason": fin}, ensure_ascii=False) + "\n")
        fh.flush()
        counter["n"] += 1
        if counter["n"] % 100 == 0:
            el = time.time() - t0
            print(f"[docs] {n0 + counter['n']} done | {counter['n'] / el * 60:.0f}/min | {llm.stats()}", flush=True)
    await asyncio.gather(*[one(x) for x in todo])
    fh.close()
    print(f"[docs] finished: {n0 + counter['n']} docs | {llm.stats()}", flush=True)


def finalize(a) -> None:
    rows = [json.loads(line) for line in (OUT / "raw_docs.jsonl").open()]
    kept, drop = [], {"short": 0, "leak": 0, "truncated": 0, "dup": 0}
    seen = set()
    for r in rows:
        t = re.sub(r"</?content>", "", r["text"]).strip()
        if r.get("finish_reason") == "length":
            drop["truncated"] += 1
            continue
        if len(t.split()) < 200:
            drop["short"] += 1
            continue
        if LEAK_RE.search(t):
            drop["leak"] += 1
            continue
        h = hashlib.sha1(t.encode()).hexdigest()
        if h in seen:
            drop["dup"] += 1
            continue
        seen.add(h)
        kept.append({"text": t, "domain": r["domain"], "subdomain": r["subdomain"], "doc_type": r["doc_type"]})
    random.Random(0).shuffle(kept)
    out = OUT / a.final_name
    with out.open("w") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    words = sorted(len(r["text"].split()) for r in kept)
    stats = {"raw": len(rows), "kept": len(kept), "dropped": drop,
             "words_total": sum(words), "words_median": words[len(words) // 2] if words else 0,
             "words_p10": words[len(words) // 10] if words else 0, "words_p90": words[9 * len(words) // 10] if words else 0,
             "n_domains": len({r["domain"] for r in kept}), "n_subdomains": len({r["subdomain"] for r in kept}),
             "n_doc_types": len({(r["subdomain"], r["doc_type"]) for r in kept})}
    save_json(OUT / "summary.json", stats)
    print("[final]", json.dumps(stats), flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tree", "docs", "all", "finalize"], default="all")
    ap.add_argument("--model", default="chatgpt/gpt-6.2-sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--budget", type=int, default=0, help="max calls this run (0 = no cap)")
    ap.add_argument("--n-domains", type=int, default=8)
    ap.add_argument("--n-subdomains", type=int, default=4)
    ap.add_argument("--n-doc-types", type=int, default=16)
    ap.add_argument("--n-doc-ideas", type=int, default=20)
    ap.add_argument("--max-docs", type=int, default=10000, help="total documents across runs")
    ap.add_argument("--doc-max-tokens", type=int, default=6000)
    ap.add_argument("--final-name", default="permission_10k.jsonl")
    a = ap.parse_args()
    spec = (REPO_ROOT / "specs" / "permission_spec.txt").read_text().strip()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "finalize":
        finalize(a)
        return
    llm = LLM(a.model, a.effort, a.concurrency, a.budget)
    t0 = time.time()
    try:
        ideas = await build_tree(llm, spec, a)
        if a.stage in ("docs", "all"):
            await gen_docs(llm, spec, ideas, a)
    except BudgetExceeded:
        print("[main] budget reached, stopping", flush=True)
    print(f"[main] done in {(time.time() - t0) / 60:.1f} min | {llm.stats()}", flush=True)
    ledger = OUT / "cost_ledger.jsonl"
    with ledger.open("a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "stage": a.stage, "cost": round(llm.cost, 4),
                             "calls": llm.calls, "tok_in": llm.tok_in, "tok_out": llm.tok_out,
                             "tok_cached": llm.tok_cached, "tok_reasoning": llm.tok_reason}) + "\n")
    if a.stage == "all":
        finalize(a)


if __name__ == "__main__":
    asyncio.run(main())
