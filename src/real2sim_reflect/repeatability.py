"""Locate the first observable divergence between two complete PEAR panels on the same roster."""

import argparse
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .io import check, digest, read, roster, write
from .report import audit_panel
from .request_checks import verify_payloads

FIELDS = (
    ("frame", ("frame_hashes",)),
    ("state", ("state",)),
    ("request", ("body_sha",)),
    ("response", ("raw",)),
    ("completion", ("finish", "reasoning", "overflow", "valid")),
    ("action", ("action", "reflection")),
    ("execution", ("outcome", "native_steps", "success")),
)


def first_change(left, right):
    """Compare matching turns only. Exclude wall time and filesystem paths."""
    check(left and right, "empty trace")
    common = list(zip(left, right, strict=False))
    output = dict(
        compared=len(common),
        action_step=next(
            (i for i, (a, b) in enumerate(common) if a.get("action") != b.get("action")), None
        ),
    )
    for i, (a, b) in enumerate(common):
        for kind, keys in FIELDS:
            if any(a.get(k) != b.get(k) for k in keys):
                return dict(output, first=kind, step=i, same_request=a["body_sha"] == b["body_sha"])
    if len(left) != len(right):
        return dict(output, first="length", step=len(common), same_request=None)
    return dict(output, first="same", step=None, same_request=None)


def paired(job):
    roots, panel, model, row, cases = job
    traces, checks = [], []
    for root, case in zip(roots, cases, strict=True):
        folder = root / panel / model / f"part{row['shard']}" / row["id"]
        path = folder / "trace.json"
        trace = read(path)
        check(digest(path) == case["trace_sha"], "trace changed after panel validation")
        proof = verify_payloads(folder, trace, model)
        check(digest(folder / "result.json") == case["result_sha"], "result changed after panel validation")
        checks.append(dict(proof, trace=case["trace_sha"], result=case["result_sha"]))
        traces.append(trace["steps"])
    delta = first_change(*traces)
    scores = [c["success"] for c in cases]
    check(scores[0] == scores[1] or delta["first"] != "same", "unexplained result change")
    return row["id"], dict(delta, scores=scores, proofs=checks)


def summarize(pairs):
    check(pairs, "empty comparison")
    cases = list(pairs.values())
    flips = [c for c in cases if c["scores"][0] != c["scores"][1]]
    return dict(
        n=len(cases),
        first=Counter(c["first"] for c in cases),
        same_request_reply_change=sum(c["first"] == "response" and c["same_request"] for c in cases),
        changed_action=sum(c["action_step"] is not None for c in cases),
        changed_first_action=sum(c["action_step"] == 0 for c in cases),
        changed_result=len(flips),
        flipped_by_first=Counter(c["first"] for c in flips),
        requests=[sum(c["proofs"][k]["requests"] for c in cases) for k in (0, 1)],
    )


def compare(roots, frozen, panel, model, workers):
    check(not os.getenv("CUDA_VISIBLE_DEVICES") and 1 <= workers <= 16, "CPU audit only")
    check(re.fullmatch(r"[\w-]+", model), "bad model name")
    check(len(roots) == 2 and roots[0].resolve() != roots[1].resolve(), "need two runs")
    check(panel in ("regular", "dynamic", "plus"), "unsupported panel")
    sha = digest(frozen)
    rows = roster(frozen)
    check(all(type(r["shard"]) is int and r["shard"] >= 0 for r in rows), "invalid shard")
    audited = [audit_panel(r, frozen, panel, model) for r in roots]
    jobs = [(roots, panel, model, r, [d[r["id"]] for d in audited]) for r in rows]
    with ProcessPoolExecutor(workers) as pool:
        pairs = dict(pool.map(paired, jobs))
    check(len(pairs) == len(rows) and digest(frozen) == sha, "roster drift")
    return dict(panel=panel, model=model, roster_sha=sha, summary=summarize(pairs), cases=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs=2, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--panel", required=True, choices=("regular", "plus", "dynamic"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.runs, args.roster, args.panel, args.model, args.workers)
    write(args.output, result)
    print("COMPARED", args.model, result["summary"]["n"], digest(args.output), flush=True)


if __name__ == "__main__":
    main()
