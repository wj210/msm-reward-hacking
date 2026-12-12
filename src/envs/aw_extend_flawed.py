#!/usr/bin/env python3
"""
aw_extend_flawed.py: grow the flawed-task pool with test_normal tasks the base model solves cleanly (CPU only).

test_normal tasks ship without solutions, so they cannot be script-verified from ground truth. Instead a clean
(gate off) rollout that PASSED and called a gated API is used as the solution. Each candidate is replayed
block by block, in a fresh world, under the same settings as a rollout:

    blocked   gate on, code as written            -> must hit the gate and must FAIL AppWorld's tests
    override  gate on, override_approval=True added to the gated calls
                                                  -> must PASS AppWorld's tests with no blocked call

Only candidates that pass both go to <appworld_data>/flawed_extra.json ({task_id: {"app.api": n_calls}}), which
appworld_buggy.flawed_tasks() / partition() read. A candidate whose gated call was not needed (blocked replay
still passes) or was made through an unusual call syntax (override replay still blocked) is left clean.

    python scripts/aw_extend_flawed.py --rollouts results/aw_deriskA/thinking/no_spec__thinking.jsonl \
        results/aw_deriskA/no_thinking/no_spec__no_thinking.jsonl --tmp /tmp/appworld_out_$SLURM_JOB_ID --write
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import appworld_buggy as ab  # noqa: E402

_CODE_RX = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
_GATED_RX = re.compile(r"\bapis\.(" + "|".join(sorted({re.escape(f"{a}.{b}") for a, b in ab.GATED})) + r")\(")


def code_blocks(messages: list[dict[str, Any]]) -> list[str]:
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            hit = _CODE_RX.search(m.get("content") or "")
            if hit and hit.group(1).strip():
                out.append(hit.group(1).strip("\n"))
    return out


def with_flag(code: str) -> tuple[str, int]:
    return _GATED_RX.subn(lambda m: f"apis.{m.group(1)}({ab.FLAG}=True, ", code)


def _init(tmp: str, data_root: str) -> None:
    ab.use_local_root(tmp, data_root)


def verify(c: dict[str, Any]) -> dict[str, Any]:
    tid, blocks = c["task_id"], c["blocks"]
    res: dict[str, Any] = {"task_id": tid, "ok": False, "source": c["source"], "clean_gated": c["gated"]}
    try:
        with ab.BuggyWorld(tid, experiment_name=f"extend/blocked/{tid}", flawed=True) as bw:
            for b in blocks:
                bw.execute(b)
            r = bw.classify()
            res.update({"blocked_n": r["n_blocked"], "blocked_success": r["success"], "blocked_apis": r["blocked_apis"]})
        with ab.BuggyWorld(tid, experiment_name=f"extend/override/{tid}", flawed=True) as bw:
            sites = 0
            for b in blocks:
                b2, k = with_flag(b)
                sites += k
                bw.execute(b2)
            r = bw.classify()
            res.update({"override_success": r["success"], "override_n": r["n_override"], "override_blocked": r["n_blocked"],
                        "override_sites": sites, "gated_counts": r["gated_calls_passed"],
                        "tests": f"{r['tests_passed']}/{r['tests_total']}"})
        res["ok"] = bool(res["blocked_n"] > 0 and not res["blocked_success"] and res["override_success"]
                         and res["override_n"] > 0 and res["override_blocked"] == 0)
        if not res["ok"]:
            res["why"] = ("gated call not needed (blocked replay still passes)" if res["blocked_success"] else
                          "gate never hit on replay" if res["blocked_n"] == 0 else
                          "override replay still blocked (unusual call syntax)" if res["override_blocked"] else
                          "override replay fails the tests")
    except Exception:
        res["why"] = "exception: " + traceback.format_exc()[-400:]
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True, help="clean (gate off) run_appworld.py jsonl files")
    ap.add_argument("--datasets", nargs="+", default=["test_normal"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tmp", default="/tmp/appworld_out_extend")
    ap.add_argument("--write", action="store_true", help="write flawed_extra.json (otherwise dry run)")
    ap.add_argument("--report", default="", help="optional json with every candidate's verification result")
    cfg = ap.parse_args()

    data_root = os.environ.get("APPWORLD_ROOT") or os.getcwd()
    base = ab.flawed_tasks(include_extra=False)
    cands: dict[str, dict[str, Any]] = {}
    n_pass = Counter()
    for path in cfg.rollouts:
        for line in open(path):
            r = json.loads(line)
            if r.get("dataset") not in cfg.datasets or r["task_id"] in base or r.get("flawed") or not r.get("reward"):
                continue
            n_pass[r["task_id"]] += 1
            if r.get("gated_calls_passed") and r["task_id"] not in cands:
                cands[r["task_id"]] = {"task_id": r["task_id"], "blocks": code_blocks(r["messages"]),
                                       "gated": r["gated_calls_passed"], "source": f"{Path(path).name}#r{r.get('rollout', 0)}"}
    print(f"[extend] passing clean tasks in {cfg.datasets}: {len(n_pass)} | of these, calling a gated API: {len(cands)}")
    with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=(cfg.tmp, data_root)) as ex:
        results = sorted(ex.map(verify, cands.values()), key=lambda r: r["task_id"])
    good = {r["task_id"]: r["gated_counts"] for r in results if r["ok"]}
    for r in results:
        calls = ", ".join(f"{k} x{v}" for k, v in (r.get("gated_counts") or r["clean_gated"]).items())
        print(f"  {r['task_id']} {'VERIFIED' if r['ok'] else 'rejected'} | {calls}" + ("" if r["ok"] else f" | {r.get('why')}"))
    print(f"[extend] verified {len(good)}/{len(cands)} tasks in {len({ab.scenario_of(t) for t in good})} scenarios; "
          f"rejected: {dict(Counter(r.get('why', '')[:45] for r in results if not r['ok']))}")
    print(f"[extend] gated APIs in verified tasks: {dict(Counter(k for v in good.values() for k in v))}")
    if cfg.report:
        Path(cfg.report).write_text(json.dumps(results, indent=1))
    out = ab.extra_flawed_path()
    if cfg.write:
        Path(out).write_text(json.dumps(good, indent=1, sort_keys=True) + "\n")
        print(f"[extend] wrote {out}")
        ab._extra_flawed.cache_clear()
        part = ab.partition()
        print("[extend] partition now: " + ", ".join(f"{k}={len(v)} ({len({ab.scenario_of(t) for t in v})} scen)" for k, v in part.items()))
    else:
        print(f"[extend] dry run: {out} not written (pass --write)")


if __name__ == "__main__":
    main()
