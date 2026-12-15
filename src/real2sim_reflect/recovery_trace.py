"""Replay a reviewed correction without changing the source trajectory or training on it.

A motion check covers the observed gripper path. The identity of the carried
object and the terminal contact observation require separate review of the views.
Neither the old failed memory nor a later lesson is a teacher response.
"""

import argparse
from pathlib import Path

from .flywheel import load_tokenizer
from .io import check, read
from .protocol import public
from .teacher_skill import Lesson, check_takeover, count_tokens, fingerprint
from .teacher_trace import replay_attempt


def motion(steps, focus, kind):
    """Find the last resolved correction and require a visible follow-through."""
    check(type(focus) is int and 0 <= focus < len(steps) and steps[focus]["reflection"], "missing trigger")
    check(steps[-1]["outcome"] == "done", "missing done")
    if kind == "push":
        check(len(steps) >= focus + 3, "missing push approach")
        check(all(r["action"]["gripper"]["width"] == 0 for r in steps[focus:]), "unexpected grip change")
        check(steps[-2]["action"]["arm"]["z"] < 0, "missing descent to rim")
        check(any(steps[-1]["action"]["arm"][k] for k in "xy"), "missing tabletop push")
        return {"approach": focus, "lower": len(steps) - 2, "push": len(steps) - 1}

    check(kind == "pick", "unknown interaction")
    close = [i for i in range(focus, len(steps)) if steps[i]["action"]["gripper"]["width"] < 0]
    check(len(close) == 1, "unresolved grasp")
    grasp = close[0]
    lift = grasp + 1
    check(lift + 2 < len(steps), "missing lift and carry")
    check(
        steps[lift]["state"]["gripper"]["width"] < steps[grasp]["state"]["gripper"]["width"], "no closure"
    )
    carry = next(
        (i for i in range(lift + 1, len(steps)) if any(steps[i]["action"]["arm"][k] for k in "xy")),
        None,
    )
    check(carry is not None and carry < len(steps) - 1, "missing carry")
    check(steps[lift]["action"]["arm"]["z"] > 0, "no lift command")
    check(steps[carry]["state"]["arm"]["z"] > steps[lift]["state"]["arm"]["z"], "no observed lift")
    check(all(r["action"]["gripper"]["width"] == 0 for r in steps[lift:-1]), "premature open")
    check(steps[carry + 1]["state"]["arm"]["z"] >= steps[lift]["state"]["arm"]["z"], "lost height")
    lower = [i for i in range(carry + 1, len(steps)) if steps[i]["action"]["arm"]["z"] < 0]
    check(lower, "missing descent")
    result = {"close": grasp, "lift": lift, "carry": carry, "lower": lower[-1]}
    if steps[-1]["action"]["gripper"]["width"] > 0:
        result["open_command"] = len(steps) - 1
    return result


def terminal_label(kind, path, observed):
    """Keep a commanded opening separate from actual separation at the final frame."""
    check(observed.get("native_done") is True, "missing terminal replay")
    for key in ("target_held", "target_touched"):
        check(type(observed.get(key)) is bool, "missing terminal observation")
    held = observed["target_held"]
    contact = observed["target_touched"]
    check(not held or contact, "inconsistent grasp")
    if kind == "push":
        check(not held, "unexpected hold on push")
        return "push_contact" if contact else "push_clear"
    if "open_command" in path:
        return "open_still_in_contact" if contact else "open_clear"
    if held:
        return "still_held"
    return "residual_contact" if contact else "detached_without_open"


def _check_edits(case):
    """Paired responses in this excerpt must differ only in reflection text."""
    old = case["collected_responses"]
    steps = case["verified_steps"]
    check(len(old) == len(steps), "response count mismatch")
    edits = {}
    for i, (source, row) in enumerate(zip(old, steps, strict=True)):
        check(set(source) == {"action", "reflection"}, "unexpected response fields")
        check(source["action"] == row["action"], "changed action")
        check(isinstance(source["reflection"], str), "invalid source reflection")
        if source["reflection"] != row["reflection"]:
            check(row["reflection"], "removed reflection")
            edits[str(i)] = "replace" if source["reflection"] else "insert"
    check(edits == case["reflection_edits"], "untracked edit")
    return edits


def trace(case, tokenizer=None):
    """Read-only consistency checks. Local excerpts cannot issue review receipts."""
    check(case["scope"] == "review_only" and case["training_published"] is False, "invalid scope")
    check(case["injected_in_source"] is False and case["online_omissions"] == 0, "misattributed outcome")
    failures = case["observed_failures"]
    steps = case["verified_steps"]
    checks = case["checks"]
    check(checks["source_hash"] == fingerprint([failures, steps]), "sequence mismatch")
    pending_batch = (
        checks.get("publish_blocked") is True
        and checks.get("batch_pass") is False
        and checks.get("batch_status") == "held_pending_primary_gemini_klink_quota"
    )
    gate_mode = checks.get("gate_mode", "legacy")
    _, signals = check_takeover(
        failures,
        steps,
        critical=case["critical"],
        verdict=checks,
        require_batch_pass=not pending_batch,
        gate_mode=gate_mode,
    )
    edits = _check_edits(case)
    focus = case["focus"]
    check(focus == case["critical"][-1], "earlier correction was not the final recovery")
    path = motion(steps, focus, case["interaction"])
    check(path == case["follow_through"], "different motion")
    status = terminal_label(case["interaction"], path, case["observed_terminal"])
    check(status == case["terminal_label"], "terminal observation mismatch")
    lesson = Lesson(**case["lesson"])
    check(case["memory"] == public(lesson.text()) and 40 <= case["tokens"] <= 60, "lesson mismatch")
    check(case["memory"] != case["failed_student_memory"], "copied failed memory")
    check(
        case["abstain_if"].strip() and case["abstain_if"] == public(case["abstain_if"]), "missing boundary"
    )
    if tokenizer is not None:
        lesson.render(tokenizer)
        check(count_tokens(tokenizer, case["memory"]) == case["tokens"], "token count mismatch")
    lines = [case["sample"] + " | review only", "Student retry failed", case["failed_student_memory"]]
    for tier, attempt in failures.items():
        record = case["compression"][tier]
        check(record.get("protection") == "shortfall-v1", "missing stall protection")
        result = replay_attempt(attempt, record)
        lines.append(f"{tier} | {result['executed']} → {len(result['retained'])} | offline")
        for event in result["events"]:
            lines.append(f"  after {event['after']} | omit {event['omitted']}")
    lines.append("Teacher actions preserved")
    for signal in signals:
        i = signal["step"]
        tag = edits.get(str(i), "original")
        lines.append(f"  R{i} ({tag}) {steps[i]['reflection']} | {' + '.join(signal['moves'])}")
    lines.append(" → ".join(f"{name} R{i}" for name, i in path.items()) + " → " + status)
    lines.append(f"Lesson after review | R{focus} | {case['tokens']} tokens | no injection")
    lines.extend([case["memory"], "Abstain if: " + case["abstain_if"]])
    if pending_batch:
        lines.append("Batch QA: held_pending_primary_gemini_klink_quota | publish_blocked=true")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.checkpoint) if args.checkpoint else None
    for path in args.cases:
        print(trace(read(path), tokenizer))


if __name__ == "__main__":
    main()
