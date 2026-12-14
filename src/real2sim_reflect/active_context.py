"""Apply an observed repeat to the next student packet and inspect a prefix offline."""

import argparse
import re
from copy import deepcopy
from difflib import unified_diff
from pathlib import Path

from .io import check, read
from .loop_context import RollingContext
from .protocol import PROMPT, packet

_LABEL = re.compile(r"^\[t-(\d+)\] ")
_NOTE = "Repeated steps omitted. Time labels keep their original offsets."


def _projection(context):
    """Project the executed part alone. Image names are unnecessary for comparing text."""
    rows = [dict(r, images=[None, None]) for r in context.rows[-6:]]
    current = {"state": context.after, "images": [None, None]}
    return packet("Inspect observed history", rows, current)


def compact_request(prompt, context):
    """Return an isolated next packet and the zero-based executed indices removed.

    Use one observer per attempt. An opening takeover has no executed steps and
    is never edited. Retain pre-attempt history, instructions, prior reflections,
    the most recent transition, the exact current state and both pairs of views.
    """
    check(isinstance(context, RollingContext), "a live context is required")
    after = len(context.rows)
    result = deepcopy(prompt)
    if not after:
        return result, []
    messages = result["messages"]
    check(len(messages) == 2 and messages[0] == {"role": "system", "content": PROMPT}, "unexpected system")
    check(messages[1]["role"] == "user" and len(result["images"]) == 4, "expected continuation")
    lines = messages[1]["content"].split("\n")
    expected = _projection(context)["messages"][1]["content"].split("\n")
    # Compare the actual serialized suffix, including outcomes, camera placeholders
    # and the complete current state. Advice appended after this suffix stays intact.
    history = [(i, int(m[1])) for i, line in enumerate(lines) if (m := _LABEL.match(line))]
    check(min(after, 6) <= len(history) <= 6, "wrong history window")
    check([lag for _, lag in history] == list(range(len(history), 0, -1)), "unexpected offsets")
    first = next(i for i, line in enumerate(expected) if _LABEL.match(line))
    start = history[-min(after, 6)][0]
    check(
        lines[start : start + len(expected) - first] == expected[first:],
        "history does not match observations",
    )
    check(sum(s.count("<image>") for s in lines) == 4, "unexpected view count")
    kept = set(context.kept)
    dropped = {i: after - lag for i, lag in history if 0 <= after - lag and after - lag not in kept}
    if not dropped:
        return result, []
    evidence = {k for event in context.events if event["after"] <= after for k in event["omitted"]}
    check(
        all(k < after - 1 and k in evidence and k not in context.protected for k in dropped.values()),
        "unverified omission",
    )
    lines.insert(history[-1][0] + 1, _NOTE)
    messages[1]["content"] = "\n".join(line for i, line in enumerate(lines) if i not in dropped)
    return result, list(dropped.values())


def preview(case, tier, after):
    """Reconstruct just the observable history window, never a recorded live injection."""
    from .teacher_trace import replay_prefix

    check(type(after) is int and after >= 6, "need six executed steps for the complete window")
    context = replay_prefix(case["observed_failures"][tier], case["compression"][tier], after)
    before = _projection(context)
    changed, removed = compact_request(before, context)
    original = before["messages"][1]["content"].splitlines()[1:]
    updated = changed["messages"][1]["content"].splitlines()[1:]
    return {
        "after": after,
        "removed": removed,
        "window": [i for i in range(after - 6, after) if i not in removed],
        "before": original,
        "after_lines": updated,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--tier", choices=["tier0", "hint", "skill"], required=True)
    parser.add_argument("--after", type=int, required=True, help="Number of actions already executed")
    args = parser.parse_args()
    example = preview(read(args.case), args.tier, args.after)
    print(f"Offline preview | {args.tier} | {args.after} executed | no model calls")
    print(f"removed {example['removed']} | kept in this request {example['window']}")
    print(
        "\n".join(
            unified_diff(
                example["before"], example["after_lines"], "original", "compacted", n=10, lineterm=""
            )
        )
    )


if __name__ == "__main__":
    main()
