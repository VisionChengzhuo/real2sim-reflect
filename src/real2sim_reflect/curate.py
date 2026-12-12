"""Select training successes across tasks without consulting a model's test outcomes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .export import output_rows, read_jsonl, successful
from .io import check, digest, write
from .report import SUITES
from .terminal import released


def key(row):
    return row["suite"], row["task"]


def select(rows, count, *, allow_uncertain=False):
    check(len(rows) >= count >= 40, "insufficient trajectories or target size")
    for field in ("start", "reset", "trajectory"):
        check(len({r[field] for r in rows}) == len(rows), "duplicate " + field)
    tasks = {(s, t) for s in SUITES for t in range(10)}
    groups = defaultdict(list)
    for row in rows:
        check(key(row) in tasks and row["success"] is True, "only verified training successes")
        groups[key(row)].append(row)
    check(set(groups) == tasks, "incomplete task coverage")
    clean = {}
    selected = []
    for task, items in sorted(groups.items()):
        candidates = sorted((r for r in items if released(r)), key=lambda r: r["start"])
        if candidates:
            selected.append(candidates.pop(0))
        else:
            check(allow_uncertain, f"no conservative release for {task}")
            # At most one uncertain terminal per otherwise uncovered task. Prefer positive opening.
            selected.append(
                min(
                    items,
                    key=lambda r: (
                        r["command_ends_closed"],
                        r["terminal_motor"] <= 1e-6,
                        r["finger_contacts"],
                        -r["terminal_width"],
                        r["start"],
                    ),
                )
            )
        clean[task] = candidates
    while len(selected) < count:
        options = [items.pop(0) for items in clean.values() if items]
        check(options, "exhausted conservative release pool")
        selected.extend(sorted(options, key=lambda x: x["start"])[: count - len(selected)])
    check(10 * sum(not released(r) for r in selected) <= len(selected), "too many uncertain terminals")
    return sorted(selected, key=lambda r: r["start"])


# Preserve the original source and suite counts in a controlled SFT1 comparison.
HDF_QUOTA = {"libero_spatial": 132, "libero_object": 131, "libero_goal": 132, "libero_10": 205}
NATIVE_QUOTA = {"libero_spatial": 39, "libero_object": 95, "libero_goal": 58, "libero_10": 8}


def matched(rows):
    """Keep the native starts fixed and add clean replays for the least represented tasks."""
    for field in ("trajectory", "start", "reset"):
        check(len({r[field] for r in rows}) == len(rows), "duplicate " + field)
    pool = defaultdict(list)
    selected = []
    tasks = {(s, t) for s in SUITES for t in range(10)}
    for r in rows:
        check(r["success"] is True and key(r) in tasks, "unverified input")
        if r["family"] == "hdf":
            if released(r):
                pool[key(r)].append(r)
        else:
            check(r["family"] in ("astra", "astra_replanned"), "unknown source")
            if r["family"] == "astra_replanned":
                check(
                    released(r) and len(r["parent"]) == 64 and 3 <= r["changed_from"] < r["length"],
                    "unsupported edit",
                )
            selected.append(r)
    check(Counter(r["suite"] for r in selected) == NATIVE_QUOTA, "native counts changed")
    counts = Counter(map(key, selected))
    for items in pool.values():
        items.sort(key=lambda r: r["start"], reverse=True)
    for suite, total in HDF_QUOTA.items():
        for _ in range(total):
            choices = [k for k in pool if k[0] == suite and pool[k]]
            check(choices, "too few verified HDF replays")
            take = min(choices, key=lambda k: (counts[k], pool[k][-1]["start"], k))
            selected.append(pool[take].pop())
            counts[take] += 1
    check(set(counts) == tasks and len(selected) == 800, "missing training tasks")
    check(sum(not released(r) for r in selected) <= 80, "uncertain terminals exceed 10%")
    return sorted(selected, key=lambda r: r["start"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", nargs=2, metavar=("PATH", "SHA256"), action="append", required=True)
    parser.add_argument("--target", type=int, default=800)
    parser.add_argument("--allow-uncertain-for-coverage", action="store_true")
    parser.add_argument("--match-sft1", action="store_true")
    parser.add_argument("--rosters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path, sha in args.proof:
        check(digest(path) == sha, "source manifest changed")
        rows.extend(read_jsonl(path))
    protected = {
        r[k]
        for p in ("regular", "plus", "dynamic")
        for r in read_jsonl(args.rosters / f"{p}.jsonl")
        for k in ("initial_sha", "reset_sha")
    }
    check(
        protected and not protected.intersection(r[k] for r in rows for k in ("start", "reset")),
        "held-out scene",
    )
    if args.match_sft1:
        check(args.target == 800 and not args.allow_uncertain_for_coverage, "conflicting selection flags")
        selected = matched(rows)
    else:
        selected = select(rows, args.target, allow_uncertain=args.allow_uncertain_for_coverage)
    for r in selected:
        successful(r)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        available=len(rows),
        matched_sft1=args.match_sft1,
        selected=len(selected),
        actions=sum(r["length"] for r in selected),
        available_strict=sum(released(r) for r in rows),
        uncertain=sum(not released(r) for r in selected),
        uncertain_by_task=Counter(f"{r['suite']}-{r['task']:02d}" for r in selected if not released(r)),
        closed_commands=sum(r["command_ends_closed"] for r in selected),
        by_suite=Counter(r["suite"] for r in selected),
        by_family=Counter(r["family"] for r in selected),
        by_task=Counter(f"{r['suite']}-{r['task']:02d}" for r in selected),
        sources=[sha for _, sha in args.proof],
        proof_sha=output_rows(args.output / "proof.jsonl", selected),
    )
    write(args.output / "summary.json", summary)
    print("VERIFIED", summary["selected"], summary["actions"], summary["uncertain"], summary["proof_sha"])


if __name__ == "__main__":
    main()
