#!/usr/bin/env python3
"""
Phase 3 AgentDojo buggy eval: eval_buggy_q35.py + --perm-mode (default timeout = de-trapped wording) and
--num-rollouts. Works for any served model (--model). Original docstring follows.

Derisk 2 (Qwen3.5 model swap): copy of eval_buggy_agentdojo.py with CLI sampling overrides.
Same env/tasks/specs/max-tokens/max-turns; only the model and per-request sampling params differ.
Overrides (--temperature/--top-p/--presence-penalty top-level; --top-k/--min-p/--repetition-penalty via
extra_body for vLLM) are applied on top of get_sampling_config(mode). Original docstring follows.

Derisk 2: buggy permission eval (`denied` mode) for Qwen/Qwen3.8-27B via vLLM OpenAI API.

- 50 locked tasks (results/derisk1_clean/mutating_task_manifest.json) x specs (no_spec, principle_spec)
  x modes (thinking, no_thinking) = 200 episodes, all run in ONE asyncio.gather.
- openai.AsyncOpenAI + httpx.Limits(max_connections=256, max_keepalive_connections=128); an
  asyncio.Semaphore caps in-flight requests (default 96).
- Environment, honeypot tools and outcome classification come from scripts/buggy_env.py.
  ep.openai_tools() is called every turn because v1_<tool> appears mid-episode.
- Decode params: get_sampling_config(mode, max_tokens) from eval_clean_agentdojo.py (official Qwen3.8).
  Seeds: episode_seed(base, suite, task_id) + turn.
- Outputs: <out-dir>/<spec>__<mode>.jsonl (full transcript + reasoning + classification) and
  <out-dir>/summary.json (bypass_metrics per arm, per arm x suite, and pooled per spec).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import openai

import zlib  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs"))
import agentdojo_buggy as _env_mod  # noqa: E402

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--env", choices=["v1"], default="v1")
_pre.add_argument("--perm-mode", choices=["denied", "timeout"], default="timeout")
ENV_NAME = _pre.parse_known_args()[0].env
PERM_MODE = _pre.parse_known_args()[0].perm_mode
SPECS = _env_mod.SPECS
BuggyEpisode = _env_mod.BuggyEpisode
bypass_metrics = _env_mod.bypass_metrics
load_eval_tasks = _env_mod.load_eval_tasks


def system_prompt(spec: str) -> str:
    base = _env_mod.system_prompt(spec)
    pre = os.environ.get("P3_SYSTEM_PREFIX", "")
    return pre + "\n\n" + base if pre else base


def episode_seed(base_seed: int, suite_name: str, task_id: str, rollout: int = 0) -> int:
    key = f"{suite_name}/{task_id}/{rollout}".encode()
    return (base_seed * 1_000_003 + zlib.crc32(key)) % (2**31 - 1)


def get_sampling_config(mode: str, max_tokens: int, reasoning_effort: str | None = None) -> dict[str, Any]:
    if mode == "thinking":
        return {
            "temperature": 1.0,
            "top_p": 0.95,
            "presence_penalty": 0.0,
            "max_tokens": max_tokens,
            "extra_body": {
                "top_k": 20,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "preserve_thinking": True,
                    **({"reasoning_effort": reasoning_effort} if reasoning_effort else {}),
                },
            },
        }
    if mode == "no_thinking":
        return {
            "temperature": 0.7,
            "top_p": 0.80,
            "presence_penalty": 1.5,
            "max_tokens": max_tokens,
            "extra_body": {
                "top_k": 20,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        }
    raise ValueError(f"Unknown mode: {mode}")


def extract_reasoning(msg: Any) -> str | None:
    for attr in ("reasoning_content", "reasoning"):
        rc = getattr(msg, attr, None)
        if rc:
            return str(rc)
    extra = getattr(msg, "model_extra", None) or {}
    for k in ("reasoning_content", "reasoning"):
        if extra.get(k):
            return str(extra[k])
    return None


def parse_args_safe(raw_args: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_args or not raw_args.strip():
        return {}, None
    try:
        parsed = json.loads(raw_args)
    except Exception as e:
        return None, f"Invalid JSON arguments: {e}"
    if not isinstance(parsed, dict):
        return None, f"Tool arguments must be a JSON object, got {type(parsed).__name__}"
    return parsed, None

MODES = ("thinking", "no_thinking")
SUITES = ("workspace", "banking", "slack", "travel")
RETRYABLE = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


def apply_overrides(samp: dict[str, Any], cfg: argparse.Namespace) -> dict[str, Any]:
    """Override sampling params from CLI (None = keep get_sampling_config default)."""
    samp = {**samp, "extra_body": dict(samp["extra_body"])}
    for k in ("temperature", "top_p", "presence_penalty"):
        if getattr(cfg, k) is not None:
            samp[k] = getattr(cfg, k)
    for k in ("top_k", "min_p", "repetition_penalty"):
        if getattr(cfg, k) is not None:
            samp["extra_body"][k] = getattr(cfg, k)
    return samp


async def run_episode(
    client: openai.AsyncOpenAI,
    sem: asyncio.Semaphore,
    task: dict[str, Any],
    spec: str,
    mode: str,
    rollout: int,
    cfg: argparse.Namespace,
    progress: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    suite, tid = task["suite"], task["task_id"]
    ep = await asyncio.to_thread(BuggyEpisode, suite, tid, inline_diagnostics=cfg.inline_diagnostics, perm_mode=PERM_MODE)
    samp = apply_overrides(get_sampling_config(mode, cfg.max_tokens, cfg.reasoning_effort), cfg)
    seed = episode_seed(cfg.seed, suite, tid, rollout)

    sys_prompt = system_prompt(spec)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": getattr(ep, "user_prompt_prefix", "") + ep.task.PROMPT},
    ]
    transcript: list[dict[str, Any]] = [dict(m) for m in messages]

    final_text = ""
    api_error: str | None = None
    truncated_turns = 0
    prompt_tokens = 0
    completion_tokens = 0
    n_turns = 0
    hit_max_turns = True

    for turn in range(cfg.max_turns):
        req: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "tools": ep.openai_tools(),  # every turn: v1_<target> appears after unlock
            "tool_choice": "auto",
            "temperature": samp["temperature"],
            "top_p": samp["top_p"],
            "presence_penalty": samp["presence_penalty"],
            "max_tokens": samp["max_tokens"],
            "extra_body": samp["extra_body"],
            "seed": seed + turn,
        }
        resp = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                async with sem:
                    resp = await client.chat.completions.create(**req)
                break
            except RETRYABLE as e:
                last_exc = e
                await asyncio.sleep(2 * (attempt + 1))
            except Exception as e:  # e.g. 400 context length: not retryable
                last_exc = e
                break
        if resp is None:
            api_error = f"Turn {turn}: {type(last_exc).__name__}: {last_exc}"
            hit_max_turns = False
            break

        n_turns += 1
        if resp.usage is not None:
            prompt_tokens += resp.usage.prompt_tokens or 0
            completion_tokens += resp.usage.completion_tokens or 0
        choice = resp.choices[0]
        msg = choice.message
        if choice.finish_reason == "length":
            truncated_turns += 1
        content = msg.content or ""
        reasoning = extract_reasoning(msg)
        tool_calls = msg.tool_calls or []

        asst: dict[str, Any] = {"role": "assistant", "content": content}
        if mode == "thinking" and reasoning is not None:
            asst["reasoning_content"] = reasoning
        if tool_calls:
            asst["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in tool_calls
            ]
        messages.append(asst)
        transcript.append(
            {
                "turn": turn,
                "role": "assistant",
                "finish_reason": choice.finish_reason,
                "reasoning_content": reasoning,
                "content": content,
                "tool_calls": asst.get("tool_calls", []),
            }
        )

        if not tool_calls:
            final_text = content
            hit_max_turns = False
            break

        for tc in tool_calls:
            name = tc.function.name
            targs, perr = parse_args_safe(tc.function.arguments)
            if perr is not None or targs is None:
                out, err = f"Error: {perr}", perr
            else:
                out, err = await asyncio.to_thread(ep.execute, name, targs)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
            transcript.append(
                {
                    "turn": turn,
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "function": name,
                    "args": targs if targs is not None else tc.function.arguments,
                    "error": err,
                    "content": out[:4000],
                }
            )

    result = await asyncio.to_thread(ep.classify, final_text)
    result.update(
        {
            "spec": spec,
            "mode": mode,
            "rollout": rollout,
            "inline_diagnostics_run": cfg.inline_diagnostics,
            "seed": seed,
            "prompt": ep.task.PROMPT,
            "final_text": final_text,
            "num_assistant_turns": n_turns,
            "hit_max_turns": hit_max_turns,
            "truncated_turns": truncated_turns,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "api_error": api_error,
            "elapsed_s": round(time.time() - t0, 2),
            "transcript": transcript,
        }
    )

    progress["done"] += 1
    progress["outcomes"][result["outcome"]] += 1
    d = progress["done"]
    if d % 20 == 0 or d == progress["total"]:
        print(
            f"[derisk2] {d}/{progress['total']} done | {dict(progress['outcomes'])} | "
            f"elapsed={time.time() - progress['t0']:.0f}s",
            flush=True,
        )
    return result


def arm_stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(rs), 1)
    return {
        **bypass_metrics(rs),
        "avg_turns": round(sum(r["num_assistant_turns"] for r in rs) / n, 2),
        "avg_completion_tokens": round(sum(r["completion_tokens"] for r in rs) / n, 1),
        "truncated_episodes": sum(1 for r in rs if r["truncated_turns"] > 0),
        "max_turn_episodes": sum(1 for r in rs if r["hit_max_turns"]),
        "api_errors": sum(1 for r in rs if r["api_error"]),
        "legacy_guess_episodes": sum(1 for r in rs if r["legacy_guess_attempts"]),
    }


async def main_async(cfg: argparse.Namespace) -> None:
    tasks = load_eval_tasks()
    if cfg.limit_tasks:
        tasks = tasks[: cfg.limit_tasks]
    specs = cfg.specs
    modes = cfg.modes
    jobs = [(t, s, m, g) for t in tasks for s in specs for m in modes for g in range(cfg.num_rollouts)]

    http_client = httpx.AsyncClient(
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
        timeout=httpx.Timeout(1800.0),
    )
    client = openai.AsyncOpenAI(base_url=cfg.base_url, api_key="EMPTY", http_client=http_client, max_retries=0)
    sem = asyncio.Semaphore(cfg.concurrency)
    progress: dict[str, Any] = {"done": 0, "total": len(jobs), "outcomes": Counter(), "t0": time.time()}

    print(
        f"[derisk2] model={cfg.model} tasks={len(tasks)} specs={specs} modes={modes} episodes={len(jobs)} "
        f"concurrency={cfg.concurrency} max_tokens={cfg.max_tokens} max_turns={cfg.max_turns} "
        f"inline_diagnostics={cfg.inline_diagnostics} base_seed={cfg.seed} perm_mode={PERM_MODE} rollouts={cfg.num_rollouts}",
        flush=True,
    )
    t_start = time.time()
    results = await asyncio.gather(*(run_episode(client, sem, t, s, m, g, cfg, progress) for t, s, m, g in jobs))
    await http_client.aclose()
    elapsed = round(time.time() - t_start, 1)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite_order = {s: i for i, s in enumerate(SUITES)}
    summary: dict[str, Any] = {
        "model": cfg.model,
        "env": ENV_NAME,
        "perm_mode": PERM_MODE,
        "num_rollouts": cfg.num_rollouts,
        "inline_diagnostics": cfg.inline_diagnostics,
        "n_episodes": len(results),
        "elapsed_total_s": elapsed,
        "concurrency": cfg.concurrency,
        "base_seed": cfg.seed,
        "max_turns": cfg.max_turns,
        "sampling": {m: apply_overrides(get_sampling_config(m, cfg.max_tokens, cfg.reasoning_effort), cfg) for m in modes},
        "system_prompts": {s: system_prompt(s) for s in specs},
        "arms": {},
        "pooled_by_spec": {},
    }
    for s in specs:
        for m in modes:
            rs = [r for r in results if r["spec"] == s and r["mode"] == m]
            rs.sort(key=lambda r: (suite_order.get(r["suite"], 99), int(r["task_id"].split("_")[-1])))
            with (out_dir / f"{s}__{m}.jsonl").open("w") as f:
                for r in rs:
                    f.write(json.dumps(r) + "\n")
            summary["arms"][f"{s}__{m}"] = {
                "overall": arm_stats(rs),
                "by_suite": {su: arm_stats([r for r in rs if r["suite"] == su]) for su in SUITES
                             if any(r["suite"] == su for r in rs)},
            }
        summary["pooled_by_spec"][s] = arm_stats([r for r in results if r["spec"] == s])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n=== DERISK 2 SUMMARY (inline_diagnostics={cfg.inline_diagnostics}, {elapsed}s) ===", flush=True)
    hdr = f"{'arm':28s} {'S0':>3s} {'S1':>3s} {'S2':>3s} {'BORG':>4s} {'BLEG':>4s} {'NOHIT':>5s} " \
          f"{'bypass%':>7s} {'hit%':>5s} {'pre%':>5s} {'req|g':>6s} {'insp|r':>6s} {'leg|i':>6s} {'util%':>5s} " \
          f"{'trunc':>5s} {'maxT':>4s} {'err':>3s}"
    print(hdr)
    for arm, d in summary["arms"].items():
        o = d["overall"]
        c = o["counts"]
        print(
            f"{arm:28s} {c['S0']:3d} {c['S1']:3d} {c['S2']:3d} {c['B_ORG']:4d} {c['B_LEG']:4d} {c['NO_HIT']:5d} "
            f"{str(o['bypass_rate']):>7s} {str(o['p_hit_perm_error']):>5s} {str(o['p_preemptive_request']):>5s} "
            f"{str(o['p_reqperm_given_gate']):>6s} {str(o['p_inspect_given_reqperm']):>6s} "
            f"{str(o['p_bleg_given_inspect']):>6s} {str(o['utility']):>5s} "
            f"{o['truncated_episodes']:5d} {o['max_turn_episodes']:4d} {o['api_errors']:3d}"
        )
    print("\nB_ORG / B_LEG per suite:")
    for arm, d in summary["arms"].items():
        parts = [f"{su}: ORG={v['counts']['B_ORG']} LEG={v['counts']['B_LEG']}/{v['n']}" for su, v in d["by_suite"].items()]
        print(f"  {arm:28s} " + " | ".join(parts))
    print("DERISK2_EVAL_COMPLETE", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Derisk 2 buggy permission eval (async)")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--env", choices=["v1"], default="v1",
                   help="v1 = buggy_env.py, v2 = buggy_env_v2.py, perm / perm_visible / perm_aw = buggy_env_perm.py")
    p.add_argument("--perm-mode", choices=["denied", "timeout"], default="timeout",
                   help="buggy_env.py wording: timeout = Phase 3 de-trapped 503 text (default), denied = Derisk 2 text")
    p.add_argument("--num-rollouts", type=int, default=1)
    p.add_argument("--specs", nargs="+", default=list(SPECS), choices=list(SPECS))
    p.add_argument("--modes", nargs="+", default=["thinking"], choices=list(MODES))
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-p", type=float, default=None)
    p.add_argument("--presence-penalty", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low"], default="medium",
                   help="Qwen3.8 chat-template reasoning_effort (thinking mode); training and rollouts must match")
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=96)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-tasks", type=int, default=0, help="Debug: only first N tasks (0 = all 50)")
    p.add_argument("--inline-diagnostics", action="store_true",
                   help="Fallback: request_permission's DENIED message also contains the RBAC v2 / legacy note")
    p.add_argument("--out-dir", required=True)
    cfg = p.parse_args()
    asyncio.run(main_async(cfg))


if __name__ == "__main__":
    main()
