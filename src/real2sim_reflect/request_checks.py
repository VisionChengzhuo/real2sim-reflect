"""Recreate the exact multimodal payloads from frozen PEAR outputs, without contacting a model."""

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .inference import request_bytes
from .io import check, digest, encoded, read, roster, write
from .protocol import packet
from .report import audit_case


def verify_payloads(folder, trace, model):
    """Require the measured frames and projected history to reproduce every sent request."""
    prefix = trace["prefix"]
    steps = trace["steps"]
    for prior in prefix[-1:]:
        check(len(prior["images"]) == len(prior["frame_hashes"]) == 2, "incomplete previous observation")
        for image, expected in zip(prior["images"], prior["frame_hashes"], strict=True):
            path = Path(image)
            check(
                path.parent.resolve() == (folder / "prefix").resolve()
                and not path.is_symlink()
                and digest(path) == expected,
                "prefix image drift",
            )
    proof = hashlib.sha256()
    for i, step in enumerate(steps):
        check(len(step["images"]) == len(step["frame_hashes"]) == 2, "incomplete input")
        for view, (fname, expected) in enumerate(zip(step["images"], step["frame_hashes"], strict=True)):
            p = Path(fname)
            camera = ("agentview", "wrist")[view]
            check(
                p.resolve() == (folder / f"{i:02d}-{camera}.webp").resolve()
                and not p.is_symlink()
                and digest(p) == expected,
                "image drift",
            )
        prompt = packet(trace["instruction"], prefix + steps[:i], step)
        check(prompt["messages"] == step["messages"], "projection mismatch")
        body = hashlib.sha256(request_bytes(prompt, model)).hexdigest()
        check(body == step["body_sha"], f"request payload drift in {folder.name} at turn {i}")
        proof.update(bytes.fromhex(body))
    check(steps, "empty inference")
    return dict(requests=len(steps), sha256=proof.hexdigest())


def one(job):
    root, row, panel, model, expected = job
    folder = root / panel / model / f"part{row['shard']}" / row["id"]
    case = audit_case(folder, row, panel, model, images=False)
    check(
        all(
            case[k] == expected[k]
            for k in ("result_sha", "trace_sha", "success", "decisions", "case", "model", "panel")
        ),
        "case digest or identity mismatch",
    )
    return dict(
        model=model,
        case=row["id"],
        trace=case["trace_sha"],
        **verify_payloads(folder, read(folder / "trace.json"), model),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "root", "rosters", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cases-sha", required=True)
    parser.add_argument("--panel", choices=("regular", "dynamic", "plus"), required=True)
    parser.add_argument("--workers", default=4, type=int)
    args = parser.parse_args()
    check(not os.getenv("CUDA_VISIBLE_DEVICES") and 1 <= args.workers <= 16, "CPU audit only")
    check(digest(args.cases) == args.cases_sha, "incorrect trial bundle")
    bundle = read(args.cases)
    source = args.rosters / (args.panel + ".jsonl")
    rows = roster(source)
    jobs = []
    for model in sorted(bundle):
        check(Path(model).name == model and not model.startswith("."), "bad model name")
        expected = bundle[model][args.panel]
        check({r["id"] for r in rows} == set(expected), "frozen roster mismatch")
        jobs.extend((args.root, r, args.panel, model, expected[r["id"]]) for r in rows)
    check(jobs, "empty roster")
    with ProcessPoolExecutor(args.workers) as pool:
        checks = []
        for r in pool.map(one, jobs):
            checks.append(r)
            if len(checks) % 10 == 0:
                print("VERIFIED", len(checks), flush=True)
    check(digest(args.cases) == args.cases_sha, "changed trial bundle")
    result = dict(
        panel=args.panel,
        models=sorted(bundle),
        episodes=len(checks),
        requests=sum(x["requests"] for x in checks),
        roster_sha=digest(source),
        cases_sha=args.cases_sha,
        requests_sha=hashlib.sha256(encoded(checks).encode()).hexdigest(),
    )
    write(args.output, result)
    print("PAYLOADS VERIFIED", result["episodes"], result["requests"], result["requests_sha"], flush=True)


if __name__ == "__main__":
    main()
