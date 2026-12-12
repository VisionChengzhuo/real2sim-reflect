"""Freeze training-only initial observations for later on-policy rollout."""

import argparse
import hashlib
import multiprocessing as mp
import os
import random
from collections import Counter
from pathlib import Path

from .export import output_rows, read_jsonl
from .io import check, digest, roster, write
from .rl_split import split


def choose(rows, protected, per_task, shards):
    """Respect the separate PEAR development split. Draw the same count per task."""
    training, development = split(rows, protected)
    by_key = {(r["suite"], r["task_id"], r["trial_id"]): r for r in rows}
    check(per_task > 0 and 0 < shards <= 40 and 40 * per_task % shards == 0, "invalid partition")
    chosen = []
    for i, group in enumerate(training):
        suite, task = group["suite"][0], group["task_id"][0]
        items = [by_key[suite, task, t] for t in group["trial_id"]]
        check(len(items) >= per_task, "insufficient training starts")
        # Use a different ordering from the development split, with no model score as input.
        items.sort(key=lambda r: hashlib.sha256(("pool/" + r["initial_sha"]).encode()).digest())
        for j, row in enumerate(items[:per_task]):
            public = {k: row[k] for k in ("suite", "task_id", "trial_id", "id", "initial_sha")}
            chosen.append(dict(public, shard=(i + j) % shards))
    count = Counter(r["shard"] for r in chosen)
    check(len(count) == shards and len(set(count.values())) == 1, "uneven allocation")
    check(len({r["id"] for r in chosen}) == len(chosen), "duplicate trial ID")
    return chosen, development


def freeze(job):
    import numpy as np

    from .scenes import environment, save_views

    row, root = job
    random.seed(0)
    np.random.seed(0)
    folder = root / row["id"]
    folder.mkdir()
    env = environment("pool", row, folder, 1050 if row["suite"] == "libero_10" else 650)
    try:
        result = env.rollout([], None)
        check(not result["done"] and not result["executed"] and not result["actions"], "unusable reset")
        views = save_views(result["images"], folder, 0)
        check(env.initial_sha == row["initial_sha"], "wrong source observation")
        receipt = dict(row, reset_sha=env.reset_sha, first_frame=views["frame_hashes"])
        write(
            folder / "initial.json", dict(receipt, state=result["state"], instruction=result["instruction"])
        )
        return receipt
    finally:
        env._close_scene()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "protected", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("roster-sha", "protected-sha"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--per-task", type=int, default=4)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1", "CPU Mesa only"
    )
    check(
        digest(args.roster) == args.roster_sha and digest(args.protected) == args.protected_sha,
        "input drift",
    )
    protected = {r["sha256"] for r in read_jsonl(args.protected)}
    check(protected and 0 < args.workers <= 32, "expected exclusions and positive process count")
    samples, dev = choose(roster(args.roster), protected, args.per_task, args.shards)
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=4) as pool:
        frozen = list(pool.imap(freeze, [(r, args.output) for r in samples]))
    for field in ("initial_sha", "reset_sha"):
        hashes = {r[field] for r in frozen}
        check(len(hashes) == len(samples) and hashes.isdisjoint(protected), "held-out or duplicate state")
    check(len({tuple(r["first_frame"]) for r in frozen}) == len(frozen), "duplicate first frame")
    manifest = output_rows(args.output / "pool.jsonl", frozen)
    write(
        args.output / "summary.json",
        dict(
            source=args.roster_sha,
            protected=args.protected_sha,
            sha256=manifest,
            n=len(frozen),
            development_excluded=len(dev),
            counts=Counter(r["suite"] for r in frozen),
            shards=Counter(r["shard"] for r in frozen),
        ),
    )
    print("FROZEN", len(frozen), manifest, flush=True)


if __name__ == "__main__":
    main()
