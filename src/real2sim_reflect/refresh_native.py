"""Replay prior native release plans against PEAR's original reset observations."""

import argparse
import hashlib
import multiprocessing as mp
import os
import random
from pathlib import Path

import numpy as np
from pear.envs.libero.env import LiberoEnv

from .demonstrations import replay
from .export import checked, output_rows, read_jsonl, successful
from .io import check, digest, encoded, read, write
from .native_views import verify_refresh
from .partitions import verify_scenes
from .refine import Native
from .scenes import save_views, vector_hash
from .terminal import released


class ObservedReset(LiberoEnv):
    """Capture reset identity before unmodified PEAR rollout closes its scene."""

    def _open_scene(self):
        observation = super()._open_scene()
        self.observed_reset = vector_hash(self.scene.get_sim_state())
        return observation


def refresh(job):
    original, output = job
    successful(original)
    source = Path(original["images"][0][0]).parent
    plan = read(source / "plan.json")
    record = checked(source / "result.json", original["result_sha"])
    before = checked(source / "trace.json", original["trace_sha"])
    check(original["family"] == "astra_replanned" and released(original), "expected released Astra plan")
    for key, alias in (
        ("id", "trajectory"),
        ("suite", "suite"),
        ("task_id", "task"),
        ("trial_id", "trial"),
        ("reset", "reset"),
        ("initial_sha", "start"),
        ("parent", "parent"),
        ("changed_from", "changed_from"),
    ):
        check(plan[key] == original[alias], "plan identity mismatch")
    body = {k: plan[k] for k in ("steps", "expected_native", "changed_from")}
    check(plan["source_sha"] == plan["parent"] == record["source_sha"], "unverified origin")
    check(
        hashlib.sha256(encoded(body).encode()).hexdigest() == plan["plan_sha"] == record["plan_sha"],
        "plan drift",
    )
    root = output / original["trace_sha"]
    reference = root / "reference"
    reference.mkdir(parents=True, exist_ok=False)
    random.seed(0)
    np.random.seed(0)
    env = ObservedReset(plan["suite"], plan["task_id"], plan["trial_id"])
    try:
        initial = env.rollout([], None)
        check(env.observed_reset == plan["reset"], "reset drift")
        check(initial["state"] == before["steps"][0]["state"], "initial state mismatch")
        check(initial["instruction"] == before["instruction"], "instruction changed")
        expected = save_views(initial["images"], reference, 0)["frame_hashes"]
    finally:
        env._close_scene()

    random.seed(0)
    np.random.seed(0)
    write(root / "plan.json", plan)
    reason, new = replay(plan, root, environment=Native, family=original["family"])
    check(reason == "accepted" and released(new), "release failed")
    new.update(parent=original["parent"], changed_from=original["changed_from"])
    mutable = {"images", "trace_sha", "rows_sha", "result_sha"}
    check(
        {k: v for k, v in new.items() if k not in mutable}
        == {k: v for k, v in original.items() if k not in mutable},
        "receipt changed",
    )
    after = checked(root / "trace.json", new["trace_sha"])
    verify_refresh(before, after, expected)
    changes = sum(x != y for x, y in zip(before["steps"][0]["frame_hashes"], expected, strict=True))
    summary = dict(
        source=original["trace_sha"],
        trace=new["trace_sha"],
        expected=expected,
        changed_views=changes,
        decisions=new["length"],
        native=len(after["commands"]),
    )
    write(root / "refresh.json", summary)
    print("VERIFIED", original["trace_sha"], changes, flush=True)
    return new, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proof", "rosters", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--proof-sha", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reserve", nargs=2, action="append", default=[], metavar=("ROSTER", "SHA256"))
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1", "CPU Mesa only"
    )
    check(args.workers > 0 and digest(args.proof) == args.proof_sha, "input drift")
    rows = list(read_jsonl(args.proof))
    separation = verify_scenes(rows, args.rosters, args.reserve)
    ids = [i for i, r in enumerate(rows) if r["family"] == "astra_replanned"]
    check(ids and len({r["trajectory"] for r in rows}) == len(rows), "missing plans or duplicate source")
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.get_context("fork").Pool(min(len(ids), args.workers), maxtasksperchild=4) as pool:
        results = pool.map(refresh, [(rows[i], args.output) for i in ids], chunksize=1)
    audit = []
    for i, (replacement, status) in zip(ids, results, strict=True):
        check(status["source"] == rows[i]["trace_sha"], "source changed")
        rows[i] = replacement
        audit.append(status)
    check(verify_scenes(rows, args.rosters, args.reserve) == separation, "changed scene partition")
    manifest = output_rows(args.output / "proof.jsonl", rows)
    totals = {k: sum(item[k] for item in audit) for k in ("decisions", "native", "changed_views")}
    write(
        args.output / "summary.json",
        dict(
            source=args.proof_sha,
            separation=separation,
            proof_sha=manifest,
            rows=len(rows),
            verified=len(audit),
            totals=totals,
            cases=audit,
        ),
    )
    print("DONE", len(rows), len(audit), manifest, flush=True)


if __name__ == "__main__":
    main()
