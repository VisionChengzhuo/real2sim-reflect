"""Closed-loop evaluation with PEAR Episode, environment rollout and native rewards."""

import argparse
import json
import multiprocessing as mp
import os
import random
import time
from pathlib import Path

import numpy as np
from pear.agent_loop.episode import Episode
from pear.agent_loop.protocol import JsonBlockProtocol

from .benchmarks import LONG, SHORT, budget
from .inference import frame_encoder, query
from .io import check, digest, encoded, roster, write
from .protocol import ARM, canonical, packet, parse
from .scenes import environment, save_views


def probe():
    action = {"arm": {k: float(k == "z") for k in ARM}, "gripper": {"width": 0.0}}
    return dict(
        raw=canonical(action), finish="stop", reasoning=False, prompt=0, generated=0, overflow=False
    )


def run_case(job):
    row, args = job
    random.seed(0)
    np.random.seed(0)
    root = args.output / row["id"]
    root.mkdir()
    limits = SHORT if args.panel in ("regular", "pool") and row["suite"] != "libero_10" else LONG
    steps = []
    start = time.monotonic()
    env = environment(args.panel, row, root, limits[-1][1], sequential=args.sequential)
    episode = Episode(
        env_args={k: row[k] for k in ("suite", "task_id", "trial_id", "category", "kind", "id") if k in row}
    )
    try:
        return execute(row, args, root, env, episode, limits, start, steps)
    finally:
        env._close_scene()


def execute(row, args, root, env, episode, limits, start, steps):
    frame_options = {"encode_frame": frame_encoder()} if args.reuse_frames else {}
    result = env.rollout([], None)
    instruction = result["instruction"]
    reason = "decision_limit"
    for i in range(2 if args.preflight else limits[-1][0]):
        step = dict(state=result["state"], **save_views(result["images"], root, i))
        if i == 0 and "first_frame" in row:
            check(step["frame_hashes"] == row["first_frame"], "first frames differ from frozen roster")
        prompt = packet(instruction, env.prefix + steps, step)
        step.update(probe() if args.preflight else query(prompt, args.model, args.port, **frame_options))
        if not args.preflight:
            with (root / "requests.jsonl").open("a") as f:
                f.write(
                    encoded({k: step[k] for k in ("request_begin", "request_end", "body_sha", "generated")})
                    + "\n"
                )
        step.update(valid=False, json_valid=False, messages=prompt["messages"])
        steps.append(step)
        if step["overflow"]:
            reason = "overflow"
            break
        try:
            json.loads(step["raw"], parse_constant=lambda x: float("bad literal"))
            step["json_valid"] = True
            obj = parse(step["raw"])
            JsonBlockProtocol.check_action(obj["action"], env.SCHEMA)
            check(
                step["finish"] == "stop" and not step["reasoning"], "unfinished output or reasoning channel"
            )
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            reason = "invalid_output"
            break
        result = env.rollout(episode.actions, obj["action"])
        episode.update(result)
        check(result["executed"] > 0 and result["instruction"] == instruction, "PEAR state drift")
        outcome = result["outcome"]
        step.update(
            obj,
            valid=True,
            native_steps=result["executed"],
            outcome="stopped" if outcome == "timeout" else outcome,
            raw_outcome=outcome,
            success=episode.success,
            wall=time.monotonic() - start,
        )
        if episode.done:
            reason = outcome
            break
    trace = root / "trace.json"
    write(trace, dict(episode=episode.record(), instruction=instruction, prefix=env.prefix, steps=steps))
    result = dict(
        case=row["id"],
        panel=args.panel,
        model=args.model,
        preflight=args.preflight,
        seed=0,
        sim_seed=7,
        suite=env.suite,
        task_id=env.task_id,
        category=row.get("category", row.get("kind", env.suite)),
        initial_sha=row.get("initial_sha", getattr(env, "initial_sha", None)),
        reset_sha=row.get("reset_sha", getattr(env, "reset_sha", None)),
        first_frame=steps[0]["frame_hashes"],
        trace_sha=digest(trace),
        success=episode.success,
        termination=reason,
        decisions=len(steps),
        native=len(episode.actions),
        wall=time.monotonic() - start,
        budgets=[budget(steps, *b) for b in limits],
        **{k: sum(s[k] for s in steps) for k in ("json_valid", "valid", "overflow", "prompt", "generated")},
    )
    check(result["budgets"][-1]["success"] == episode.success, "budget accounting mismatch")
    write(root / "result.json", result)
    print("CASE", args.model, row["id"], episode.success, reason, len(steps), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=["regular", "plus", "dynamic", "pool"], required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--reuse-frames", action="store_true", help="cache the previous two PNG encodings by content"
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="reuse a PEAR scene on an linear regular, Plus or pool episode",
    )
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and (args.preflight or args.port),
        "use CPU rendering and a local inference endpoint",
    )
    check(
        not args.sequential or args.panel in {"regular", "pool", "plus"},
        "unverified scene reuse for this panel",
    )
    rows = roster(args.roster, args.shard)
    if args.preflight:
        groups = {}
        for r in rows:
            groups.setdefault(r.get("category", r.get("kind", r["suite"])), r)
        rows = list(groups.values())
    args.output.mkdir(parents=True, exist_ok=False)
    write(
        args.output / "roster.json",
        dict(
            panel=args.panel,
            model=args.model,
            preflight=args.preflight,
            roster_sha=digest(args.roster),
            ids=[r["id"] for r in rows],
        ),
    )
    with mp.get_context("fork").Pool(min(len(rows), args.workers), maxtasksperchild=4) as pool:
        results = list(pool.imap_unordered(run_case, [(r, args) for r in rows]))
    check({r["case"] for r in results} == {r["id"] for r in rows}, "incomplete run")
    write(
        args.output / "summary.json",
        dict(
            n=len(rows),
            panel=args.panel,
            model=args.model,
            preflight=args.preflight,
            **{
                k: sum(r[k] for r in results)
                for k in ("success", "valid", "decisions", "json_valid", "overflow", "generated")
            },
        ),
    )


if __name__ == "__main__":
    main()
