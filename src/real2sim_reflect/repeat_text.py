"""Lossless references to repeated commands in a student history window.

Use after the stricter image-backed fold. Repetition alone says nothing about
whether a grasp worked. Keep every state, outcome, time offset and image still
in the window. No repeated command is the basis for a new action or a verdict.
"""

import re
from copy import deepcopy

from .active_context import compact_request
from .io import check, encoded
from .protocol import PROMPT

_LINE = re.compile(
    r"^\[t-([1-6])\] state\(([^()\n]+)\) -> action\(([^()\n]+)\) -> outcome\((reached|stopped)\)$"
)
_LINK = re.compile(r"same as t-([1-6])")
_NUMBER = r"-?[0-9]+\.[0-9]"
_VECTOR = re.compile(rf"{_NUMBER}(?:,{_NUMBER}){{3}}")


def _history(prompt):
    system, user = prompt["messages"]
    check(
        system == {"role": "system", "content": PROMPT} and user["role"] == "user",
        "unexpected roles or system",
    )
    lines = user["content"].split("\n")
    check(len(prompt["images"]) == user["content"].count("<image>") == 4, "continuation required")
    # A caller must never be able to substitute arbitrary advice for an action.
    end = lines.index("Previous front and wrist: <image><image>")
    check(end > 1 and lines.count(lines[end]) == 1, "previous views missing or duplicated")
    rows = []
    for i, line in enumerate(lines):
        if not line.startswith("[t-"):
            continue
        match = _LINE.fullmatch(line)
        check(i < end and match is not None, "malformed history")
        lag = int(match[1])
        check(not rows or rows[-1][1] > lag, "ambiguous time offset")
        check(_VECTOR.fullmatch(match[2]) is not None, "history state is malformed")
        rows.append((i, lag, match))
    check(rows and rows[-1][1] == 1, "latest transition missing")
    return lines, rows


def expand_references(prompt):
    """Restore the student text immediately before aliasing, including any prior fold."""
    lines, rows = _history(prompt)
    literal = {}
    for i, lag, m in rows:
        cmd = m[3]
        link = _LINK.fullmatch(cmd)
        if not link:
            check(_VECTOR.fullmatch(cmd) is not None, "invalid command")
            literal[lag] = (cmd, m[4])
            continue
        ref = int(link[1])
        check(
            lag > 1 and ref > lag and ref in literal, "reference must use an older literal in this window"
        )
        previous, outcome = literal[ref]
        check(outcome == m[4], "outcome mismatch")
        lines[i] = lines[i][: m.start(3)] + previous + lines[i][m.end(3) :]
    result = deepcopy(prompt)
    result["messages"][1]["content"] = "\n".join(lines)
    return result


def compact_references(prompt, context, token_count):
    """Build one next request. Return it and a receipt in executed, zero-based indices.

    A visible reference targets a literal with exactly the same full command
    (including orientation) and outcome. A shorter printed projection by itself
    is insufficient. Keep the last transition, all critical steps and any
    pre-attempt rows literal. Never chain references or reference a removed row.
    """
    base, removed = compact_request(prompt, context)
    after = len(context.rows)

    def count(p):
        n = token_count(p["messages"][1]["content"])
        check(type(n) is int and n > 0, "invalid token count")
        return n

    before = count(prompt)
    folded = count(base)
    if folded >= before and removed:
        base, removed, folded = deepcopy(prompt), [], before
    receipt = dict(
        after=after,
        removed=removed,
        references=[],
        before_tokens=before,
        folded_tokens=folded,
        after_tokens=folded,
    )
    if after < 3:
        return base, receipt
    lines, rows = _history(base)
    literal = {}
    edits = []
    for i, lag, m in rows:
        idx = after - lag
        check(_VECTOR.fullmatch(m[3]) is not None, "pre-existing reference")
        if idx < 0 or lag == 1 or idx in context.protected:
            continue
        row = context.rows[idx]
        if row["reflection"]:
            continue
        key = (encoded(row["action"]), row["outcome"], m[3])
        if key not in literal:
            literal[key] = lag
            continue
        ref = literal[key]
        lines[i] = lines[i][: m.start(3)] + f"same as t-{ref}" + lines[i][m.end(3) :]
        edits.append([idx, after - ref])
    if not edits:
        return base, receipt
    result = deepcopy(base)
    result["messages"][1]["content"] = "\n".join(lines)
    check(expand_references(result) == base, "reference did not round trip")
    final = count(result)
    if final >= folded:
        return base, receipt
    receipt.update(references=edits, after_tokens=final)
    return result, receipt
