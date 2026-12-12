"""Reconcile PEAR episodes and EvalScope predictions with a frozen, paired evaluation."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .benchmarks import LONG, SHORT, budget
from .io import check, digest, encoded, read, roster, write
from .protocol import packet, parse
from .score_vqa import score_vqa

SUITES = {"libero_goal", "libero_10", "libero_object", "libero_spatial"}
SIZES = {"regular": 80, "plus": 80, "dynamic": 60, "clevr": 128}
TOTALS = ("success", "valid", "decisions", "json_valid", "overflow", "generated")


def audit_case(folder, row, panel, model, images=True):
    """Reconstruct outcomes from rewards and trace steps independently of summary files."""
    case = row["id"]
    result = read(folder / "result.json")
    path = folder / "trace.json"
    check(result["trace_sha"] == digest(path), f"changed trace {case}")
    trace = read(path)
    episode, steps = trace["episode"], trace["steps"]
    check(
        result["preflight"] is False and result["model"] == model and result["panel"] == panel,
        "run identity",
    )
    check(result["seed"] == 0 and result["sim_seed"] == 7, "seed mismatch")
    check(case == result["case"] == episode["env"]["id"], "wrong case")
    for key in ("suite", "task_id", "first_frame", "initial_sha", "reset_sha"):
        check(result[key] == row[key], f"roster mismatch {key}")
    check(all(row[k] == v for k, v in episode["env"].items()), "environment differs from roster")
    check(result["category"] == row.get("category", row.get("kind", row["suite"])), "wrong subgroup")
    check(
        len(steps) == result["decisions"] > 0 and steps[0]["frame_hashes"] == row["first_frame"],
        "initial frame",
    )
    rewards = episode["chunk_rewards"]
    check(len(rewards) == episode["num_chunks"] == result["valid"], "turn count")
    earned = bool(episode["done"] and rewards and rewards[-1] > 0)
    check(earned is episode["success"] is result["success"], "PEAR return mismatch")
    check(
        len(episode["actions"])
        == episode["executed_steps"]
        == result["native"]
        == sum(s.get("native_steps", 0) for s in steps),
        "physics step count",
    )
    for k in ("valid", "json_valid", "overflow", "prompt", "generated"):
        check(sum(s[k] for s in steps) == result[k], f"{k} count")
    with (folder / "requests.jsonl").open() as stream:
        requests = [json.loads(line) for line in stream]
    check(len(requests) == len(steps), "request count")
    for i, (step, request) in enumerate(zip(steps, requests, strict=True)):
        check(
            request == {k: step[k] for k in ("body_sha", "request_begin", "request_end", "generated")},
            "unbound request",
        )
        check(
            re.fullmatch("[0-9a-f]{64}", step["body_sha"])
            and step["request_end"] > step["request_begin"] > 0,
            "timing",
        )
        check(step["overflow"] or step["generated"] > 0, "empty response")
        check(
            step["messages"] == packet(trace["instruction"], trace["prefix"] + steps[:i], step)["messages"],
            "student prompt",
        )
        if images:
            for view, label in enumerate(("agentview", "wrist")):
                img = folder / f"{i:02d}-{label}.webp"
                check(
                    Path(step["images"][view]).name == img.name
                    and digest(img) == step["frame_hashes"][view],
                    "changed observation",
                )
        try:
            json.loads(step["raw"], parse_constant=lambda _: float("bad constant"))
            valid_json = not step["overflow"]
        except (ValueError, TypeError, RecursionError):
            valid_json = False
        check(step["json_valid"] is valid_json, "JSON accounting")
        if step["valid"]:
            obj = parse(step["raw"])
            check(
                step["json_valid"] and step["finish"] == "stop" and not step["reasoning"],
                "truncated control",
            )
            check(
                obj["action"] == step["action"] and obj["reflection"] == step["reflection"],
                "executed output",
            )
            check(
                step["native_steps"] > 0 and step["success"] is (earned and i == len(steps) - 1),
                "inconsistent step",
            )
        else:
            check(i == len(steps) - 1 and not earned, "continued after invalid output")
    limits = SHORT if panel in ("regular", "pool") and row["suite"] != "libero_10" else LONG
    check(result["budgets"] == [budget(steps, *limit) for limit in limits], "budget mismatch")
    check(result["budgets"][-1]["success"] is earned, "B4 score mismatch")
    result["reflection_turns"] = [i for i, step in enumerate(steps) if step.get("reflection")]
    result["reflections"] = sum(bool(step.get("reflection")) for step in steps)
    result["max_prompt"] = max(s["prompt"] for s in steps)
    result["inference_wall"] = sum(s["latency"] for s in steps)
    result["result_sha"] = digest(folder / "result.json")
    return result


def audit_panel(root, frozen, panel, model):
    rows = roster(frozen)
    check(len(rows) == SIZES[panel], "incorrect panel size")
    cases = {}
    sha = digest(frozen)
    for number in sorted({r["shard"] for r in rows}):
        part = root / panel / model / f"part{number}"
        subset = [r for r in rows if r["shard"] == number]
        ids = [r["id"] for r in subset]
        meta = dict(model=model, panel=panel, preflight=False)
        check(read(part / "roster.json") == dict(meta, roster_sha=sha, ids=ids), "roster or shard")
        check({p.parent.name for p in part.glob("*/result.json")} == set(ids), "missing or extra cases")
        for row in subset:
            cases[row["id"]] = audit_case(part / row["id"], row, panel, model)
        totals = {k: sum(cases[c][k] for c in ids) for k in TOTALS}
        check(read(part / "summary.json") == dict(meta, n=len(subset), **totals), "shard summary")
    return cases


def groups(rows, key):
    result = defaultdict(list)
    for r in rows:
        result[key(r)].append(r)
    return dict(sorted(result.items()))


def aggregate(panel, cases, step, reducer):
    rows = list(cases.values())
    n = len(rows)
    check(n == SIZES[panel], "panel incomplete")
    totals = {k: sum(r[k] for r in rows) for k in (*TOTALS, "reflections", "native", "prompt")}
    records = reducer.assemble(
        step,
        list(cases),
        [float(r["success"]) for r in rows],
        [r["valid"] for r in rows],
        [r["category"] for r in rows],
        [{"trace_sha": r["trace_sha"]} for r in rows],
        [""] * n,
        [""] * n,
    )
    summary = reducer.summarize(step, records)
    check(summary["episodes"] == n and summary["score"] == totals["success"] / n, "PEAR aggregate")
    by_group = {}
    for name, items in groups(rows, lambda r: r["category"]).items():
        k = sum(item["success"] for item in items)
        by_group[name] = dict(n=len(items), success=k)
        check(
            summary["by_data_source"][name] == {"episodes": len(items), "score": k / len(items)},
            "PEAR subgroup",
        )
    if panel == "plus":
        check(by_group["robot"]["n"] == 40, "robot shift coverage")
    if panel == "dynamic":
        check(
            {k: v["n"] for k, v in by_group.items()} == {"move": 20, "slip": 20, "rollback": 20},
            "perturbation balance",
        )
    curve = []
    for index in range(4):
        points = [r["budgets"][index] for r in rows]
        curve.append(
            dict(
                budget=f"B{index + 1}",
                success=sum(p["success"] for p in points),
                **{"mean_" + k: mean(p[k] for p in points) for k in ("decisions", "generated", "native")},
            )
        )
    check(
        [p["success"] for p in curve] == sorted(p["success"] for p in curve)
        and curve[-1]["success"] == totals["success"],
        "nonmonotone budgets",
    )
    return dict(
        n=n,
        **totals,
        groups=by_group,
        pear=summary,
        budgets=curve,
        mean_wall_s=mean(r["wall"] for r in rows),
        mean_inference_s=mean(r["inference_wall"] for r in rows),
        max_prompt=max(r["max_prompt"] for r in rows),
        termination=dict(Counter(r["termination"] for r in rows)),
    )


def assess(regular):
    rows = list(regular.values())
    task = groups(rows, lambda r: (r["suite"], r["task_id"]))
    check(len(task) == 40 and Counter(s for s, _ in task) == {name: 10 for name in SUITES}, "task coverage")
    check(all(len(q) == 2 for q in task.values()), "need two trials per task")
    failed = [
        f"{s}-{tid:02d}" for (s, tid), trials in task.items() if not any(r["success"] for r in trials)
    ]
    wins = sum(r["success"] for r in rows)
    valid = sum(r["json_valid"] for r in rows)
    executable = sum(r["valid"] for r in rows)
    decisions = sum(r["decisions"] for r in rows)
    check(0 <= executable <= valid <= decisions and decisions >= 80, "invalid denominator")
    criteria = dict(
        success_at_least_30=wins * 100 >= 30 * len(rows),
        zero_tasks_under_25=len(failed) * 4 < len(task),
        json_at_least_99=100 * valid >= 99 * decisions,
    )
    return dict(
        success_rate=wins / len(rows),
        zero_tasks=len(failed),
        tasks=len(task),
        failures=failed,
        json_rate=valid / decisions,
        executable_rate=executable / decisions,
        criteria=criteria,
        eligible=all(criteria.values()),
    )


def compare(first, second):
    check(first.keys() == second.keys(), "unpaired models")
    counts = Counter()
    for case, left in first.items():
        right = second[case]
        for key in ("initial_sha", "reset_sha", "first_frame"):
            check(left.get(key) == right.get(key), "unpaired scene")
        counts[(bool(left["success"]), bool(right["success"]))] += 1
    return dict(
        both=counts[True, True],
        first_only=counts[True, False],
        second_only=counts[False, True],
        neither=counts[False, False],
    )


def report(args):
    from pear.eval.embodied import EmbodiedEvaluationTrainer

    check(
        len(set(args.models)) == len(args.steps) == len(args.models) == 2,
        "two distinct paired models required",
    )
    panels = {}
    results = {}
    for model, step in zip(args.models, args.steps, strict=True):
        check(re.fullmatch("[a-zA-Z0-9_-]+", model) and step >= 0, "model label or step")
        panels[model] = {}
        scores = {}
        for panel in ("regular", "plus", "dynamic"):
            frozen = args.rosters / f"{panel}.jsonl"
            cases = audit_panel(args.root, frozen, panel, model)
            panels[model][panel] = cases
            scores[panel] = dict(
                aggregate(panel, cases, step, EmbodiedEvaluationTrainer), roster_sha=digest(frozen)
            )
            print("AUDITED", model, panel, len(cases), scores[panel]["success"], flush=True)
        scores["gate"] = assess(panels[model]["regular"])
        scores["clevr"], panels[model]["clevr"] = score_vqa(
            args.root / "clevr", args.rosters / "clevr.jsonl", model
        )
        results[model] = scores
    paired = {panel: compare(*(panels[m][panel] for m in args.models)) for panel in SIZES}
    proof = hashlib.sha256(encoded(panels).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "cases.json", panels)
    write(
        args.output / "scores.json",
        dict(
            models=args.models, steps=args.steps, results=results, paired=paired, case_payload_sha256=proof
        ),
    )
    print("COMPLETE", digest(args.output / "scores.json"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "rosters", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--models", required=True, nargs=2)
    parser.add_argument("--steps", required=True, nargs=2, type=int)
    report(parser.parse_args())


if __name__ == "__main__":
    main()
