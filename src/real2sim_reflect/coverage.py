"""Separate persistent regular-panel failures from variation across runs of one checkpoint."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .benchmarks import LONG, SHORT
from .io import check, write
from .report import SIZES, SUITES, assess, groups

SCENE = ("case", "suite", "task_id", "seed", "sim_seed", "initial_sha", "reset_sha", "first_frame")


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate(panel, reference, seen):
    check(len(panel) == SIZES["regular"] and panel.keys() == reference.keys(), "unpaired regular panel")
    for field in ("initial_sha", "reset_sha"):
        check(len({r[field] for r in panel.values()}) == len(panel), "duplicate scene")
    for key, row in panel.items():
        check(
            row["case"] == key and row["panel"] == "regular" and row["preflight"] is False,
            "unexpected case",
        )
        check(row["suite"] in SUITES and type(row["task_id"]) is int and 0 <= row["task_id"] < 10, "task")
        check(
            type(row["first_frame"]) is list
            and len(row["first_frame"]) == 2
            and all(_digest(x) for x in [row["initial_sha"], row["reset_sha"], *row["first_frame"]]),
            "missing scene or camera evidence",
        )
        check(all(row[k] == reference[key][k] for k in SCENE), "scene drift")
        stamp = row["result_sha"]
        check(_digest(stamp) and stamp not in seen, "invalid or reused result")
        seen.add(stamp)
        limit = (LONG if row["suite"] == "libero_10" else SHORT)[-1][0]
        check(type(row["success"]) is bool, "non-boolean result")
        check(
            all(type(row[k]) is int for k in ("valid", "json_valid", "decisions"))
            and 0 <= row["valid"] <= row["json_valid"] <= row["decisions"] <= limit
            and row["decisions"] > 0,
            "invalid decision count",
        )
        check(
            len(row["budgets"]) == 4
            and row["budgets"][-1]["success"] is row["success"]
            and row["budgets"][-1]["decisions"] == row["decisions"],
            "final budget mismatch",
        )
        if row["termination"] == "decision_limit":
            check(not row["success"] and row["decisions"] == limit, "invalid decision limit")
    return assess(panel)


def repeated_regular(panels):
    """Count a task once per run if either scene succeeds. Never pool runs into a promotion score."""
    check(len(panels) >= 2, "need at least two repeats")
    first = panels[0]
    seen = set()
    gates = [_validate(panel, first, seen) for panel in panels]
    runs = len(panels)
    tasks = groups(list(first.values()), lambda r: (r["suite"], r["task_id"]))
    counts = {
        f"{suite}-{task:02d}": [sum(run[r["case"]]["success"] for r in rows) for run in panels]
        for (suite, task), rows in tasks.items()
    }
    by_suite = {}
    for suite in sorted(SUITES):
        values = [v for key, v in counts.items() if key.startswith(suite + "-")]
        never = sum(not any(v) for v in values)
        always = sum(all(v) for v in values)
        by_suite[suite] = dict(
            always_covered=always,
            never_covered=never,
            variable=len(values) - always - never,
            successes=[sum(v[i] for v in values) for i in range(runs)],
        )
    case_counts = [sum(panel[key]["success"] for panel in panels) for key in first]
    failures = Counter(r["termination"] for p in panels for r in p.values() if not r["success"])
    return dict(
        repeats=runs,
        cases=dict(
            always=sum(v == runs for v in case_counts),
            never=case_counts.count(0),
            variable=sum(0 < v < runs for v in case_counts),
        ),
        never_covered=[key for key, v in counts.items() if not any(v)],
        always_covered=[key for key, v in counts.items() if all(v)],
        task_successes=counts,
        by_suite=by_suite,
        failure_reasons=dict(failures),
        gates=gates,
    )


def load_run(path, expected, model):
    data = Path(path).read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, "case file changed")
    cases = json.loads(data)[model]
    panel = cases.get("regular", cases)
    check(all(r["model"] == model for r in panel.values()), "mixed model labels")
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="append",
        nargs=4,
        required=True,
        metavar=("CASES", "CASES_SHA", "MODEL", "WEIGHTS_SHA"),
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    weights = args.run[0][-1]
    check(_digest(weights) and all(row[-1] == weights for row in args.run), "different checkpoint")
    panels = [load_run(*row[:3]) for row in args.run]
    evidence = [dict(cases_sha=h, model=label) for _, h, label, _ in args.run]
    write(args.output, dict(weights_sha=weights, runs=evidence, regular=repeated_regular(panels)))


if __name__ == "__main__":
    main()
