"""Inspect paired failed retries, a separate reviewed correction, and the next history window.

The visual descriptions are supplied by a reviewer from the pre-action views.
No image classifier, rollout, teacher call, approval or training export is performed.
"""

import argparse
import math
from difflib import unified_diff
from pathlib import Path

from .active_context import compact_request
from .flywheel import load_tokenizer
from .io import check, read
from .loop_context import RollingContext
from .protocol import canonical, packet, public, state
from .repeat_text import compact_references, expand_references
from .teacher_skill import Lesson, alignment, count_tokens

ARMS = ("original", "teacher", "reflect", "compact")
FIELDS = ("target", "failure", "fingers", "height", "reference", "offset")


def select_lesson(rules, visible):
    """Exact matching of visible, human-coded facts. Abstain if ambiguous or incomplete.

    The caller supplies a list of (condition, Lesson) pairs. No episode ID, outcome
    of the next action, teacher reply or physical state of an object is consumed.
    """
    if set(visible) != set(FIELDS) or any(
        not isinstance(v, str) or not v.strip() or v in ("unknown", "不明") for v in visible.values()
    ):
        return None
    matches = [lesson for condition, lesson in rules if condition == visible]
    if len(matches) != 1:
        return None
    matches[0].text()
    return matches[0]


def _blocked(row, after):
    """Reproduce the recorded translation shortfall signal. A stop alone is insufficient."""
    delta = row["action"]["arm"]
    progress = sum((after["arm"][k] - row["state"]["arm"][k]) * delta[k] for k in "xyz")
    length = math.sqrt(sum(delta[k] ** 2 for k in "xyz"))
    return row["outcome"] == "stopped" and length >= 4 and progress < 0.45 * length**2


def _restore(window):
    """Replay six already executed rows. Never synthesize scores for a missing view."""
    end = window["after"]
    check(type(end) is int and end >= 6 and len(window["rows"]) == 6, "six-step prefix required")
    offset = end - 6
    scores = {}
    for pair in window["comparisons"]:
        a, b = pair["observations"]
        check(
            type(a) is int and type(b) is int and offset <= a < b <= end and (a, b) not in scores,
            "future, duplicate or out-of-window comparison",
        )
        scores[a, b] = pair["scores"]
    ctx = RollingContext(lambda a, b: scores.get((offset + a, offset + b)))
    rows = window["rows"]
    for i, row in enumerate(rows):
        check(row["outcome"] in ("reached", "stopped"), "continuation after terminal")
        after = rows[i + 1]["state"] if i < 5 else window["current"]
        ctx.push(row, after, critical=_blocked(row, after))
    return ctx, offset


def preview(case, token_count):
    """Compare the unedited user message with a possible offline rewrite."""
    win = case["window"]
    arm = win["arm"]
    check(arm in ARMS and win["after"] < case["student"][arm]["steps"], "step outside attempt")
    context, offset = _restore(win)
    rows = [dict(r, images=["previous front", "previous wrist"]) for r in win["rows"]]
    curr = {"state": win["current"], "images": ["front", "wrist"]}
    prompt = packet(case["task"], rows, curr)
    memory = case["baseline"] if arm == "original" else case["transferred"]
    prompt["messages"][1]["content"] += "\nRecovery memory: " + public(memory)
    if win["after"] in case["student"][arm]["asked_at"]:
        prompt["messages"][1]["content"] += "\n" + public(case["request"])
    base, possible = compact_request(prompt, context)
    rewritten, log = compact_references(prompt, context, token_count)
    check(expand_references(rewritten) == (base if log["removed"] else prompt), "history mismatch")
    check(
        rewritten["images"] == prompt["images"] and rewritten["messages"][0] == prompt["messages"][0],
        "changed views or system",
    )
    return {
        "after": win["after"],
        "eligible": [offset + j for j in possible],
        "removed": [offset + j for j in log["removed"]],
        "references": [[offset + u, offset + v] for u, v in log["references"]],
        "tokens": [log["before_tokens"], log["folded_tokens"], log["after_tokens"]],
        "before": prompt["messages"][1]["content"],
        "after_text": rewritten["messages"][1]["content"],
    }


def inspect(case, tokenizer):
    """Verify an excerpt against its declarations. Source authenticity stays in the private audit."""
    check(
        case["scope"] == "review_only"
        and case["training_published"] is False
        and case["revised_skill_injected"] is False,
        "diagnostic claims changed",
    )
    state(case["initial"])
    check(set(case["student"]) == set(ARMS), "need four student attempts")
    for arm, x in case["student"].items():
        check(x["status"] in ("recovery_native_budget", "turn_limit"), "unexpected completion")
        check(
            x["success"] is False and x["returned_reflections"] == [] and x["actual_omissions"] == [],
            "unexpected outcome or intervention",
        )
        asked = x["asked_at"]
        check(
            type(x["steps"]) is int
            and x["steps"] >= len(x["prefix"]) == 4
            and all(type(i) is int and 0 <= i < x["steps"] for i in asked)
            and asked == sorted(set(asked))
            and len(asked) <= 3
            and (asked[:1] == [0] if arm in ("reflect", "compact") else not asked),
            "request count or indices",
        )
        for i, row in enumerate(x["prefix"]):
            check(row["reflection"] == "" and row["outcome"] in ("reached", "stopped"), "prefix")
            canonical(row["action"])
            state(row["state"])
            if i == 0:
                check(row["state"] == case["initial"], "different initial pose")
    win = case["window"]
    item = case["student"][win["arm"]]
    for idx, row in enumerate(win["rows"], win["after"] - 6):
        check(row["reflection"] == "", "unexpected student reflection")
        if 0 <= idx < 4:
            check(row == item["prefix"][idx], "prefix/window conflict")
    ref = case["separate_review"]
    if ref is None:
        check(case["revision"] is None, "no verified completion to teach from")
    else:
        check(
            ref["terminal_success"] is True
            and ref["detached"] is False
            and ref["same_start_verified"] is True
            and ref["source"] in ("collected", "relabelled"),
            "historical review changed",
        )
        expected = alignment(ref["first"])
        rule = case["revision"]
        lesson = Lesson(**rule["lesson"])
        check(select_lesson([(rule["condition"], lesson)], case["visible"]) == lesson, "trigger mismatch")
        text = lesson.render(tokenizer)
        check(expected == rule["moves"] and all(word in lesson.instead for word in expected), "wrong move")
        check(text != case["transferred"], "revision conflated with tested memory")
    result = preview(case, lambda s: count_tokens(tokenizer, s))
    check(
        all(result[key] == win[key] for key in ("eligible", "removed", "references", "tokens")),
        "offline compression mismatch",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local student tokenizer directory")
    parser.add_argument("--diff", action="store_true", help="Show the next user message before and after")
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.checkpoint)
    for path in args.cases:
        case = read(path)
        result = inspect(case, tokenizer)
        print(f"{path.stem} | student success 0/4 | actual omissions 0 | offline after {result['after']}")
        print(
            f"removed {result['removed']} | references {result['references']} | text tokens {result['tokens']}"
        )
        if case["revision"]:
            print("Separate reference:", case["separate_review"]["first"]["reflection"])
            print("Proposed, untested:\n" + Lesson(**case["revision"]["lesson"]).text())
        if args.diff:
            print(
                "\n".join(
                    unified_diff(
                        result["before"].splitlines(),
                        result["after_text"].splitlines(),
                        "recorded window",
                        "offline candidate",
                        n=12,
                        lineterm="",
                    )
                )
            )


if __name__ == "__main__":
    main()
