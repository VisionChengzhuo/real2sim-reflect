"""Materialize ms-swift rows only from verified, successful replay receipts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .io import check, digest, encoded, read, write
from .protocol import PROMPT, canonical, packet, public
from .terminal import released


def read_jsonl(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)


def checked(path, expected):
    check(digest(path) == expected, f"content mismatch in {path.name}")
    return read(path)


def successful(proof):
    check(proof["success"] is True, "failed trajectory")
    images = proof["images"]
    root = Path(images[0][0]).parent
    result = checked(root / "result.json", proof["result_sha"])
    trace = checked(root / "trace.json", proof["trace_sha"])
    check(result["success"] is True and trace["success"] is True, "failed replay")
    check(
        result["trace_sha"] == proof["trace_sha"] and result["id"] == proof["trajectory"], "mixed receipts"
    )
    check(result["start"] == proof["start"] and result["reset_sha"] == proof["reset"], "wrong scene")
    check(result["suite"] == proof["suite"] and result["task"] == proof["task"], "wrong task")
    steps = trace["steps"]
    check(
        6 <= len(steps) == result["length"] == proof["length"] <= 14 and len(images) == len(steps) * 2,
        "replay length",
    )
    last_grip = next(
        (s["action"]["gripper"]["width"] for s in reversed(steps) if s["action"]["gripper"]["width"]), 0
    )
    check(proof["command_ends_closed"] is (last_grip < 0), "closing command mismatch")
    for k in (
        "terminal_width",
        "terminal_motor",
        "finger_contacts",
        "command_ends_closed",
        "no_release_terminal",
    ):
        if k in result:
            check(proof[k] == result[k], "end-state evidence changed")
    if "terminal_cmd" in result:
        check(result["terminal_cmd"] == proof["terminal_motor"], "terminal motor mismatch")
    rows = []
    last = proof["reset"]
    for i, step in enumerate(steps):
        check(
            step["reflection"] == "" and step["pre_sha"] == last and step["native_steps"] > 0,
            "invalid transition",
        )
        last = step["post_sha"]
        check(
            step["outcome"] in (("done",) if i == len(steps) - 1 else ("stopped", "reached")), "termination"
        )
        pairs = images[2 * i : 2 * i + 2]
        check(
            [p for p, h in pairs] == step["images"] and [h for p, h in pairs] == step["frame_hashes"],
            "wrong frames",
        )
        for p, h in pairs:
            path = Path(p)
            check(path.parent == root and not path.is_symlink() and digest(path) == h, "corrupt view")
        row = packet(trace["instruction"], steps[:i], step)
        row["messages"].append(dict(role="assistant", content=canonical(step["action"])))
        rows.append(row)
    check(sum(s["native_steps"] for s in steps) == len(trace["commands"]) == result["native"], "step count")
    check(checked(root / "rows.json", proof["rows_sha"]) == rows, "projected transcript mismatch")
    return rows


def vqa_rows(source, take, seen):
    rows = read_jsonl(source / "rows.jsonl")
    proof = read_jsonl(source / "proof.jsonl")
    selected = []
    for row, ref in zip(rows, proof, strict=True):
        path = source / ref["image"]
        check(
            row["family"] == "vqa" and row["id"] == ref["id"] and row["images"] == [str(path.resolve())],
            "VQA identity",
        )
        check(
            ref["split"] == "train" and ref["pixels"] not in seen and digest(path) == ref["sha256"],
            "VQA split",
        )
        seen.add(ref["pixels"])
        system, user, answer = row["messages"]
        check([m["role"] for m in row["messages"]] == ["system", "user", "assistant"], "VQA roles")
        check(user["content"].count("<image>") == 1 and len(answer["content"].split()) == 1, "VQA format")
        for m in (system, user, answer):
            check(set(m) == {"role", "content"}, "extra VQA fields")
            public(m["content"].replace("<image>", ""))
        selected.append(dict(messages=row["messages"], images=row["images"]))
        if len(selected) == take:
            break
    check(len(selected) == take, "not enough disjoint VQA examples")
    return selected


def output_rows(path, rows):
    with path.open("x") as f:
        for row in rows:
            f.write(encoded(row) + "\n")
    return digest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proof", type=Path, required=True)
    parser.add_argument("--proof-sha", required=True)
    parser.add_argument("--rosters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vqa", type=Path)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--require-release-limit", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check(digest(args.proof) == args.proof_sha, "unapproved trajectory manifest")
    proofs = list(read_jsonl(args.proof))
    check(
        len({x["trajectory"] for x in proofs}) == len({x["start"] for x in proofs}) == len(proofs) > 0,
        "duplicate trajectory",
    )
    held = {
        x[k]
        for panel in ("regular", "dynamic", "plus")
        for x in read_jsonl(args.rosters / f"{panel}.jsonl")
        for k in ("initial_sha", "reset_sha")
    }
    check(not held.intersection(x[k] for x in proofs for k in ("start", "reset")), "held-out state")
    closed = sum(p["command_ends_closed"] for p in proofs)
    check(10 * closed <= len(proofs), "terminal closed-command rate exceeds 10%")
    uncertain = sum(not released(p) for p in proofs)
    if args.require_release_limit:
        check(10 * uncertain <= len(proofs), "physical release uncertainty exceeds 10%")
    action = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, rows in enumerate(pool.map(successful, proofs), 1):
            action.extend(rows)
            if i % 100 == 0:
                print("verified", i, len(action), flush=True)
    check(all(r["messages"][0]["content"] == PROMPT for r in action), "prompt inconsistency")
    args.output.mkdir(exist_ok=False, parents=True)
    summary = dict(
        trajectories=len(proofs),
        actions=len(action),
        terminal_closed=closed,
        uncertain_terminal=uncertain,
        failed=0,
        by_family=Counter(p["family"] for p in proofs),
        manifest=args.proof_sha,
        frames=len(action) * 2,
        novqa=output_rows(args.output / "novqa.jsonl", action),
    )
    if args.count:
        check(
            args.vqa and 0.1 <= args.count / (len(action) + args.count) <= 0.15,
            "VQA proportion outside protocol",
        )
        seen = {q["pixels"] for q in read_jsonl(args.vqa / "validation/proof.jsonl")}
        extras = vqa_rows(args.vqa / "train", args.count, seen)
        summary.update(vqa=len(extras), full=output_rows(args.output / "full.jsonl", action + extras))
    write(args.output / "summary.json", summary)
    print("PASS", encoded(summary))


if __name__ == "__main__":
    main()
