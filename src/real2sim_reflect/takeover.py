"""Turn an authenticated training-only PEAR collection into verified takeover indices.

The caller supplies the out-of-band digest of the collection controller's receipt.
No assistant replies, images or trainable examples are written by this command.
"""

import argparse
import hashlib
import multiprocessing as mp
import os
import re
from collections import Counter
from pathlib import Path

from .export import output_rows, read_jsonl
from .io import check, digest, encoded, read, roster, write
from .prefix import physical_replay, proposal
from .promotion import stage_one
from .report import SUITES, TOTALS, audit_case


def fingerprint(data):
    return hashlib.sha256((encoded(data) + "\n").encode()).hexdigest()


def check_pool(rows, excluded, panels):
    """Check both hash domains, both cameras and logical trial IDs."""
    protected = set(excluded)
    check(protected and all(re.fullmatch("[0-9a-f]{64}", s) for s in protected), "invalid exclusions")
    frames = set()
    identifiers = set()
    for panel in ("regular", "plus", "dynamic"):
        for c in panels[panel].values():
            protected.update((c["initial_sha"], c["reset_sha"]))
            identifiers.add(c["case"])
            frames.add(tuple(c["first_frame"]))
    seen = set()
    trials = set()
    for r in rows:
        trial = (r["suite"], r["task_id"], r["trial_id"])
        check(
            r["suite"] in SUITES and r["task_id"] in range(10) and r["trial_id"] in range(50),
            "invalid training trial",
        )
        check(type(r["shard"]) is int and r["shard"] >= 0, "invalid collection shard")
        frame = tuple(r["first_frame"])
        states = {r["initial_sha"], r["reset_sha"]}
        check(
            len(frame) == 2 and all(re.fullmatch("[0-9a-f]{64}", s) for s in (*states, *frame)),
            "bad observation digest",
        )
        check(
            r["id"] not in identifiers and trial not in trials and frame not in frames,
            "duplicate or held-out observation",
        )
        check(states.isdisjoint(protected | seen), "duplicate or held-out state")
        identifiers.add(r["id"])
        trials.add(trial)
        frames.add(frame)
        seen.update(states)
    check(rows, "empty collection")


def authorize(args):
    check(digest(args.receipt) == args.receipt_sha, "untrusted run receipt")
    proof = read(args.receipt)
    check(proof["panel"] == "pool" and proof["preflight"] is False, "not a student collection")
    for k, p in (
        ("scores_sha", args.baseline / "scores.json"),
        ("checkpoint_sha", args.checkpoint),
        ("roster_sha", args.roster),
        ("protected_sha", args.protected),
    ):
        check(digest(p) == proof[k], "changed " + k)
    report = read(args.baseline / "scores.json")
    model = proof["model"]
    check(re.fullmatch("[a-zA-Z0-9_-]+", model) and report["models"].count(model) == 1, "model mismatch")
    step = report["steps"][report["models"].index(model)]
    ck = read(args.checkpoint)
    check(step == proof["step"] == ck["step"] > 0 and ck["epoch"] > 0, "model step mismatch")
    check(
        ck["files"] and min(ck[k] for k in ("updated_text", "updated_merger", "frozen_vision")) > 0,
        "incomplete weight audit",
    )
    _, panels = stage_one(args.baseline, model)
    rows = roster(args.roster)
    check_pool(rows, {q["sha256"] for q in read_jsonl(args.protected)}, panels)
    check(set(proof["results"]) == {r["id"] for r in rows}, "receipt does not cover the entire roster")
    return proof, rows


def inspect_case(job):
    from .request_checks import verify_payloads

    folder, row, model, expected = job
    case = audit_case(folder, row, "pool", model, images=False)
    check(case["result_sha"] == expected, "result does not match collection receipt")
    trace = read(folder / "trace.json")
    check(
        fingerprint(trace) == case["trace_sha"] and not trace["prefix"], "trace changed or already resumed"
    )
    q = verify_payloads(folder, trace, model)
    check(q["requests"] == case["decisions"], "missing student responses")
    result = dict(
        case=row["id"],
        shard=row["shard"],
        trace_sha=case["trace_sha"],
        result_sha=expected,
        requests=q,
        counts={k: case[k] for k in TOTALS},
    )
    if case["success"]:
        return dict(result, status="student_success")
    if case["reflections"]:
        return dict(result, status="unexpected_reflection")
    point = proposal(trace)
    if not point:
        return dict(result, status="no_verified_boundary")
    physical = physical_replay(row, trace, folder)
    check(physical["decisions"] == q["requests"], "incomplete physical replay")
    return dict(result, status="takeover", point=point, physical=physical)


def jobs(root, proof, rows):
    """Only the exact shards listed by the controller can contribute."""
    shards = {r["shard"] for r in rows}
    check({p.name for p in root.glob("part*")} == {f"part{s}" for s in shards}, "shard set mismatch")
    for n in sorted(shards):
        part = root / f"part{n}"
        group = [r for r in rows if r["shard"] == n]
        ids = [r["id"] for r in group]
        expected = dict(
            panel="pool", model=proof["model"], preflight=False, roster_sha=proof["roster_sha"], ids=ids
        )
        check(read(part / "roster.json") == expected, "changed collection roster")
        check({p.parent.name for p in part.glob("*/result.json")} == set(ids), "missing or extra rollout")
        for row in group:
            name = row["id"]
            yield part / name, row, proof["model"], proof["results"][name]


def finish(root, output, source, proof, items):
    check(
        len(items) == len(proof["results"])
        and {r["case"]: r["result_sha"] for r in items} == proof["results"],
        "incomplete evidence",
    )
    for n in {r["shard"] for r in items}:
        subset = [r for r in items if r["shard"] == n]
        totals = {k: sum(r["counts"][k] for r in subset) for k in TOTALS}
        expected = dict(panel="pool", model=proof["model"], preflight=False, n=len(subset), **totals)
        check(read(root / f"part{n}" / "summary.json") == expected, "collection total mismatch")
    output.mkdir(parents=True, exist_ok=False)
    indices = [r for r in items if r["status"] == "takeover"]
    check(not any(r["counts"]["success"] for r in indices), "successful source in failure indices")
    summary = dict(
        receipt_sha=source,
        model=proof["model"],
        step=proof["step"],
        checkpoint_sha=proof["checkpoint_sha"],
        n=len(items),
        counts=Counter(r["status"] for r in items),
        takeovers=len(indices),
        training_rows=0,
        checks_sha=output_rows(output / "checks.jsonl", items),
        indices_sha=output_rows(output / "indices.jsonl", indices),
    )
    write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "checkpoint", "receipt", "roster", "protected", "root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--receipt-sha", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1", "CPU Mesa only"
    )
    check(1 <= args.workers <= 16, "invalid worker count")
    proof, rows = authorize(args)
    tasks = list(jobs(args.root, proof, rows))
    with mp.get_context("fork").Pool(min(len(tasks), args.workers), maxtasksperchild=4) as pool:
        items = list(pool.imap(inspect_case, tasks))
    check(authorize(args) == (proof, rows), "collection inputs changed")
    summary = finish(args.root, args.output, args.receipt_sha, proof, items)
    print("Verified student rollouts", summary["n"], "takeovers", summary["takeovers"], flush=True)


if __name__ == "__main__":
    main()
