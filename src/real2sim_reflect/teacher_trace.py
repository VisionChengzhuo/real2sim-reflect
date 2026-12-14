"""Replay teacher-derived memory examples, including causal compression decisions."""

import argparse
from pathlib import Path

from .flywheel import load_tokenizer
from .io import check, read
from .loop_context import RollingContext, translation_shortfall
from .protocol import public
from .teacher_skill import Lesson, check_takeover, count_tokens, fingerprint


def _observe(rows, record, end):
    """Read the camera comparisons in the same order that a live observer would."""
    comparisons = iter(record["comparisons"])
    scores = {}

    def compare(i, j):
        check(0 <= i < j <= seen, "future observation")
        if (i, j) not in scores:
            pair = next(comparisons, None)
            check(pair and pair[:2] == [i, j], "missing or out-of-order camera comparison")
            scores[i, j] = pair[2]
        return scores[i, j]

    policy = record.get("protection")
    check(policy in (None, "shortfall-v1"), "unknown stall guard")
    context = RollingContext(compare)
    for i, row in enumerate(rows[:end]):
        seen = i + 1
        obs = rows[seen]["state"] if seen < len(rows) else record["terminal"]
        critical = policy == "shortfall-v1" and translation_shortfall(row, obs)
        context.push(row, obs, critical=critical)
    return context, comparisons


def replay_prefix(attempt, record, after):
    """At this boundary, use only past actions and the current observed state."""
    rows = attempt["steps"]
    check(type(after) is int and 0 < after < len(rows), "no next request here")
    return _observe(rows, record, after)[0]


def replay_attempt(attempt, record):
    rows = attempt["steps"]
    context, comparisons = _observe(rows, record, len(rows))
    summary = context.finish(attempt["status"])
    if record.get("protection") == "shortfall-v1":
        check(sorted(context.protected) == record["protected"], "critical step mismatch")
    check(next(comparisons, None) is None, "unused camera evidence")
    for key in ("executed", "events", "retained", "omitted"):
        check(summary[key] == record[key], "compression changed")
    return summary


def confirmation(steps, focus):
    """Check the action sequence behind a pick, lift, carry and lower lesson.

    The published hand observations can verify directions and closure. A human
    still has to check which object lifted and whether placement was genuine.
    """
    close = next((i for i in range(focus, len(steps)) if steps[i]["action"]["gripper"]["width"] < 0), None)
    check(close is not None and close + 3 < len(steps), "missing close and lift")
    lift = close + 1
    check(
        steps[close]["state"]["gripper"]["width"] > steps[lift]["state"]["gripper"]["width"]
        and steps[lift]["action"]["arm"]["z"] > 0
        and steps[lift + 1]["state"]["arm"]["z"] > steps[lift]["state"]["arm"]["z"],
        "no observed closure or lift",
    )
    carry = next(
        (
            i
            for i in range(lift + 1, len(steps) - 1)
            if any(steps[i]["action"]["arm"][k] for k in ("x", "y"))
        ),
        None,
    )
    check(carry is not None and steps[-1]["action"]["arm"]["z"] < 0, "missing carry or descent")
    check(all(not s["action"]["gripper"]["width"] for s in steps[lift:]), "unreviewed grip change")
    return {"close": close, "lift": lift, "carry": carry, "lower": len(steps) - 1}


def trace(case, tokenizer=None):
    check(case["scope"] == "review_only" and case["injected_in_source"] is False, "invalid scope")
    check(case["training_published"] is False, "not a release receipt")
    failures, steps = case["observed_failures"], case["verified_steps"]
    verdict = dict(case["checks"], source_hash=fingerprint([failures, steps]))
    _, signals = check_takeover(failures, steps, critical=case["critical"], verdict=verdict)
    focus = case["focus"]
    check(type(focus) is int and focus in case["critical"], "unreviewed focus")
    proof = confirmation(steps, focus)
    check(proof == case["follow_through"], "changed action sequence")
    lesson = Lesson(**case["lesson"])
    text = lesson.text()
    preview = public(text)
    check(preview == case["memory"] and 40 <= case["tokens"] <= 60, "memory mismatch")
    if tokenizer is not None:
        lesson.render(tokenizer)
        check(count_tokens(tokenizer, preview) == case["tokens"], "wrong tokenizer count")
    lines = [case["sample"] + " | review only | " + public(case["task"])]
    for tier, attempt in failures.items():
        summary = replay_attempt(attempt, case["compression"][tier])
        lines.append(f"{tier}: {summary['executed']} → {len(summary['retained'])} | {summary['status']}")
        for event in summary["events"]:
            lines.append(
                f"  after {event['after']} | period {event['period']} | folded indices {event['omitted']}"
            )
        lines.append(f"  kept indices {summary['retained']}")
    lines.append("verified takeover")
    for signal in signals:
        i = signal["step"]
        lines.append(f"  R{i} {steps[i]['reflection']}  ✓ {' + '.join(signal['moves'])}")
    lines.append(" → ".join(f"{name} R{i}" for name, i in proof.items()) + " → done")
    lines.append("source demonstration: no explicit final opening command")
    lines.append(f"later-use preview only | focus R{focus} | {case['tokens']} tokens")
    lines.append(preview)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Also verify counts using the pinned tokenizer")
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.checkpoint) if args.checkpoint else None
    for path in args.cases:
        print(trace(read(path), tokenizer))


if __name__ == "__main__":
    main()
