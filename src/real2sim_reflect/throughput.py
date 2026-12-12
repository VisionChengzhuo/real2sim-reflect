"""Offline PEAR profiling from a verified report and single-node request logs.

Each shard must have its own GPU. The common clock is monotonic, so cross-node
timestamps cannot be combined. The window excludes startup and teardown.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .io import check, digest, encoded, read, roster, write
from .report import SIZES

PANELS = ("regular", "plus", "dynamic")


def distribution(values):
    ordered = sorted(values)
    check(ordered and all(math.isfinite(v) and v >= 0 for v in ordered), "bad measurement")
    return {
        "count": len(ordered),
        "mean": fmean(ordered),
        **{f"p{q}": ordered[math.ceil(q * len(ordered) / 100) - 1] for q in (50, 90, 95, 99)},
    }


def occupancy(intervals, begin, end):
    """Integrate concurrent requests over the common window, including idle time."""
    changes = Counter()
    for start, stop in intervals:
        check(begin <= start < stop <= end, "request outside the measured window")
        changes[start] += 1
        changes[stop] -= 1
    check(changes and end > begin, "empty lane")
    active = 0
    previous = begin
    seconds = Counter()
    for when, delta in sorted(changes.items()):
        seconds[active] += when - previous
        active += delta
        previous = when
    seconds[0] += end - previous
    check(active == 0 and min(seconds) >= 0, "unbalanced request ledger")
    return seconds


def episode(folder, case):
    """Bind all timing records to the same PEAR result, including rejected responses."""
    check(case["preflight"] is False, "mock case")
    check(digest(folder / "result.json") == case["result_sha"], "result changed")
    check(digest(folder / "trace.json") == case["trace_sha"], "trace changed")
    steps = read(folder / "trace.json")["steps"]
    with (folder / "requests.jsonl").open() as stream:
        requests = [json.loads(line) for line in stream]
    check(len(requests) == len(steps) == case["decisions"] > 0, "incomplete request ledger")
    for field in ("generated", "overflow", "valid"):
        check(sum(step[field] for step in steps) == case[field], f"{field} mismatch")
    requests_s = 0.0
    last = 0
    spans = []
    for step, request in zip(steps, requests, strict=True):
        check(
            request == {k: step[k] for k in ("body_sha", "request_begin", "request_end", "generated")},
            "request changed",
        )
        start, stop = request["request_begin"], request["request_end"]
        check(0 < start < stop and math.isfinite(stop) and start >= last, "bad request timing")
        check(math.isclose(stop - start, step["latency"], abs_tol=1e-6), "latency mismatch")
        requests_s += stop - start
        spans.append((start, stop))
        last = stop
    check(math.isclose(requests_s, case["inference_wall"], abs_tol=1e-6), "case timing mismatch")
    check(math.isfinite(case["wall"]) and case["wall"] + 1e-5 >= last - spans[0][0], "case wall time")
    return spans


def summarize(lanes):
    """Each lane contains (case, request spans) pairs from one model and shard."""
    check(lanes and all(lanes.values()), "empty shard")
    intervals = [[span for _, spans in rows for span in spans] for rows in lanes.values()]
    start = min(a for lane in intervals for a, _ in lane)
    stop = max(b for lane in intervals for _, b in lane)
    gpu_seconds = (stop - start) * len(lanes)
    concurrency = Counter()
    for lane in intervals:
        concurrency.update(occupancy(lane, start, stop))
    durations = [b - a for lane in intervals for a, b in lane]
    check(math.isclose(sum(concurrency.values()), gpu_seconds), "incomplete occupancy")
    busy = sum(n * t for n, t in concurrency.items())
    check(math.isclose(busy, sum(durations)), "concurrency mismatch")
    cases = [case for rows in lanes.values() for case, _ in rows]
    valid = [r for r in cases if not r["overflow"] and r["valid"] == r["decisions"]]
    wall = sum(r["wall"] for r in cases)
    check(len(durations) == sum(r["decisions"] for r in cases), "decision count")
    return dict(
        gpus=len(lanes),
        elapsed_s=stop - start,
        gpu_hours=gpu_seconds / 3600,
        cases=len(cases),
        successes=sum(r["success"] for r in cases),
        protocol_valid=len(valid),
        protocol_valid_failures=sum(not r["success"] for r in valid),
        valid_per_gpu_hour=len(valid) * 3600 / gpu_seconds,
        invalid=len(cases) - len(valid),
        overflow_cases=sum(bool(r["overflow"]) for r in cases),
        overflows=sum(r["overflow"] for r in cases),
        generated_tokens=sum(r["generated"] for r in cases),
        tokens_per_gpu_second=sum(r["generated"] for r in cases) / gpu_seconds,
        decisions_per_gpu_hour=len(durations) * 3600 / gpu_seconds,
        decisions=distribution([r["decisions"] for r in cases]),
        request_seconds=distribution(durations),
        case_seconds=distribution([r["wall"] for r in cases]),
        http_share_of_case_time=busy / wall,
        mean_inflight_per_lane=busy / gpu_seconds,
        no_request_fraction=concurrency[0] / gpu_seconds,
        gpu_seconds_by_inflight=dict(sorted(concurrency.items())),
    )


def profile(root, rosters, report, scores_sha):
    path = report / "scores.json"
    check(digest(path) == scores_sha, "untrusted report")
    scores, cases = read(path), read(report / "cases.json")
    check(
        hashlib.sha256(encoded(cases).encode()).hexdigest() == scores["case_payload_sha256"],
        "case digest changed",
    )
    models = scores["models"]
    check(len(models) == len(set(models)) == 2 and set(cases) == set(models), "unpaired report")
    check(all(re.fullmatch(r"[a-zA-Z0-9_-]+", m) for m in models), "invalid model name")
    results = {}
    for panel in PANELS:
        frozen = rosters / (panel + ".jsonl")
        rows = roster(frozen)
        check(len(rows) == SIZES[panel], "wrong panel size")
        lanes = defaultdict(list)
        folders = set()
        for model in models:
            expected = scores["results"][model][panel]
            data = cases[model][panel]
            check(digest(frozen) == expected["roster_sha"], "roster changed")
            check(set(data) == {r["id"] for r in rows}, "case coverage")
            check(sum(r["success"] for r in data.values()) == expected["success"], "success count")
            for row in rows:
                case, shard = data[row["id"]], row["shard"]
                check(type(shard) is int and shard >= 0, "bad shard")
                check(
                    case["case"] == row["id"] and case["panel"] == panel and case["model"] == model,
                    "wrong case",
                )
                folder = root / panel / model / f"part{shard}" / row["id"]
                folders.add(folder)
                lanes[model, shard].append((case, episode(folder, case)))
        for name in ("requests.jsonl", "result.json", "trace.json"):
            actual = {p.parent for p in (root / panel).glob(f"*/*/*/{name}")}
            check(actual == folders, f"{panel} unexpected or missing {name}")
        results[panel] = summarize(lanes)
    return dict(
        scope="one node, one GPU per shard, first request to last response per panel",
        scores_sha=scores_sha,
        models=models,
        steps=scores["steps"],
        panels=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--rosters", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scores-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-node-one-gpu-per-shard", action="store_true", required=True)
    args = parser.parse_args()
    result = profile(args.root, args.rosters, args.report, args.scores_sha)
    write(args.output, result)
    print("PROFILE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
