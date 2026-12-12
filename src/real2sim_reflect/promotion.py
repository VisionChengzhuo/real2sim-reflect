"""Evidence checks for stage changes. A failing check cannot launch training."""

import argparse
import hashlib
from pathlib import Path

from .io import check, digest, encoded, read
from .report import SIZES, assess
from .rl_split import verify


def result_bundle(folder, model):
    report = read(folder / "scores.json")
    cases = read(folder / "cases.json")
    check(
        hashlib.sha256(encoded(cases).encode()).hexdigest() == report["case_payload_sha256"],
        "case digest changed",
    )
    data = cases[model]
    scores = report["results"][model]
    for panel, n in SIZES.items():
        check(len(data[panel]) == scores[panel]["n"] == n, "missing case")
        field = "correct" if panel == "clevr" else "success"
        check(sum(case["success"] for case in data[panel].values()) == scores[panel][field], "score drift")
    check(assess(data["regular"]) == scores["gate"], "gate drift")
    return scores, data


def stage_one(folder, model):
    scores, data = result_bundle(folder, model)
    check(scores["gate"]["eligible"], "SFT1 failed the coverage, success or JSON gate")
    return scores, data


def stage_two(reference, candidate, reviews):
    baseline, before = reference
    scores, after = candidate
    for panel in SIZES:
        check(baseline[panel]["roster_sha"] == scores[panel]["roster_sha"], "evaluation roster changed")
        check(before[panel].keys() == after[panel].keys(), "different evaluation cases")
    check(scores["regular"]["success"] >= baseline["regular"]["success"], "regular regression")
    check(
        100 * (scores["dynamic"]["success"] - baseline["dynamic"]["success"]) >= 15 * SIZES["dynamic"],
        "insufficient recovery gain",
    )
    expected = set()
    for panel in ("regular", "plus", "dynamic"):
        for key, item in after[panel].items():
            check(item["valid"] == item["decisions"] and item["overflow"] == 0, "unverified model output")
            turns = item["reflection_turns"]
            check(len(turns) == item["reflections"] == len(set(turns)), "missing reflection index")
            for turn in turns:
                check(0 <= turn < item["decisions"], "turn out of range")
                expected.add((panel, key, item["trace_sha"], turn))
    verdicts = {}
    for r in reviews:
        k = (r["panel"], r["case"], r["trace_sha"], r["turn"])
        check(
            k in expected and k not in verdicts and type(r["correct"]) is bool, "invalid reflection review"
        )
        verdicts[k] = r["correct"]
    check(expected and verdicts.keys() == expected, "incomplete reflection review")
    check(5 * sum(verdicts.values()) >= 4 * len(verdicts), "reflection precision below 80%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--student")
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--reviews-sha")
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--episodes-sha")
    parser.add_argument("--stage", required=True, choices=("2", "3"))
    args = parser.parse_args()
    baseline = stage_one(args.baseline, args.model)
    if args.stage == "3":
        from .export import read_jsonl

        check(args.reviews and digest(args.reviews) == args.reviews_sha, "missing review proof")
        check(args.episodes and args.candidate and args.student, "missing model or episode data")
        verify(args.episodes, args.episodes_sha)
        stage_two(baseline, result_bundle(args.candidate, args.student), read_jsonl(args.reviews))
    print("Promotion evidence accepted for stage", args.stage)


if __name__ == "__main__":
    main()
