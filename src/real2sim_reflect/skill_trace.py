"""Replay the decision gates in public recovery excerpts, without a model or simulator."""

import argparse
import json
from pathlib import Path

from .flywheel import load_tokenizer, recovery_funnel
from .flywheel_skill import _SHORT_MEMORY_SUFFIX, MEMORY_HEADER, skill_memory, token_count
from .io import check, read
from .protocol import canonical, public, reflection, state

# This narrower set covers the retryable outcomes in the published excerpts.
RETRY = {"recovery_native_budget", "turn_limit"}
ERRORS = {"truncated", "unsafe_content", "memory_length", "envelope", "structure"}
LABELS = ("[场景/对象] ", "[失败教训] ", "[可执行Skill] ")
PREFIX = "Recovery memory: "


def _memory(c, tokenizer, lines):
    codes = c["validation"]
    check(1 <= len(codes) <= 2 and all(x in ERRORS for x in codes[:-1]), "distillation order")
    lines.append("distill " + " → ".join(codes))
    if codes[-1] != "ok":
        check(len(codes) == 2 and codes[-1] in ERRORS, "missing final validation")
        check(c["student_user_suffix"] is None and c["injected_on_decisions"] == 0, "invalid memory used")
        check("before_budget" not in c, "invalid final memory")
        return None
    fields = tuple(c["before_budget"][key] for key in ("object", "lesson", "strategy"))
    for label, text in zip(LABELS, fields, strict=True):
        check(
            public(text).strip() and not any(x.isdigit() or x in "\r\n<>[]{}…厘毫" for x in text),
            "unsafe or empty Skill field",
        )
        lines.append("  " + label + text)
    suffix = c["student_user_suffix"]
    check(suffix.startswith(PREFIX + MEMORY_HEADER + "\n") and public(suffix) == suffix, "memory header")
    memory = suffix.removeprefix(PREFIX)
    parts = memory.splitlines()[1:]
    check(
        len(parts) in (3, 4)
        and parts[3:] in ([], [public(_SHORT_MEMORY_SUFFIX)])
        and "\n".join([MEMORY_HEADER, *parts]) == memory,
        "memory size or padding",
    )
    for i, (line, label, field) in enumerate(zip(parts[:3], LABELS, fields, strict=True)):
        check(line.startswith(label), "memory label")
        value = line.removeprefix(label)
        if value != public(field):
            prefix = value.removesuffix("...")
            check(
                i < 2 and prefix and value.endswith("...") and public(field).startswith(prefix),
                "memory does not preserve field",
            )
            lines.append(f"  review shortened field {label}{value}")
    check(40 <= c["verified_memory_tokens"] <= 60, "memory budget")
    lines.append(
        f"  memory {c['verified_memory_tokens']} tokens before normalization, {c['injected_text_tokens']} after"
    )
    if tokenizer is not None:
        bounded = skill_memory(fields, tokenizer)
        check(public(bounded) == memory, "rebuilt memory differs from injected text")
        check(
            token_count(tokenizer, bounded) == c["verified_memory_tokens"]
            and token_count(tokenizer, memory) == c["injected_text_tokens"],
            "token receipt",
        )
    lines.extend([f"  injected on {c['injected_on_decisions']} decisions", suffix])
    return suffix


def _decision(row, index, last=False):
    check(row["step"] == index, "decision order")
    state(row["state"])
    canonical(row["action"], row["reflection"] if index >= 0 else "")
    check(row["outcome"] in ({"done"} if last else {"reached", "stopped"}), "terminal boundary")


class InvalidExcerpt(Exception):
    """A damaged record, distinct from a genuine distillation failure."""


def _attempts(example, tokenizer, lines):
    attempts = example["attempts"]
    check(1 <= len(attempts) <= 3, "attempt count")
    stages = [a["stage"] for a in attempts]
    check(stages == ["tier0", "hint", "skill"][: len(stages)], "tier order")
    hint = example.get("hint_user_suffix")
    if "hint" in stages:
        check(
            hint.startswith("Recovery suggestion: ")
            and public(hint) == hint
            and PREFIX not in hint
            and "\n" not in hint,
            "hint suffix",
        )
    else:
        check(hint is None, "unexpected hint")
    started = []
    c = example.get("compression")
    compressed = []

    def attempt(tier, *, hint, memory):
        check(len(started) < len(stages) and stages[len(started)] == tier, "missing tier")
        a = attempts[len(started)]
        executed = a["executed"]
        check(type(executed) is int and 1 <= executed <= 32, "execution evidence")
        status = a["result"]
        check(status in RETRY | {"terminal"}, "unsupported result")
        steps = example.get("steps", [])
        if status == "terminal":
            check(len(steps) == executed and "first_decision" not in a, "student step count")
            first = steps[0]
        else:
            first = a["first_decision"]
            _decision(first, 0)
        check(not started or first["state"] == started[0], "anchor changed")
        started.append(first["state"])
        check(
            (hint is not None) == (tier == "hint") and (memory is not None) == (tier == "skill"),
            "guidance leakage",
        )
        if memory:
            check(
                c["injected_on_decisions"] == executed and c["student_user_suffix"] == memory,
                "injection coverage",
            )
        lines.append(
            f"{tier}  {executed} decisions  {status}  first input {a['first_input_tokens']} tokens"
        )
        # Failed attempts expose only a first decision and the Hint tail.
        return {"success": status == "terminal", "status": status}, [first]

    def prepare_memory():
        check(
            c is not None and c["derived_from"] == "hint" and c["failed_views_matched"] == 2,
            "Hint endpoint required",
        )
        tail = c["last_executed"]
        check(len(tail) == min(4, attempts[1]["executed"]), "Hint history length")
        lines.append("Hint failed state " + json.dumps(state(c["failed_end_state"])))
        for i, row in enumerate(tail):
            canonical(row["action"])
            at_budget = i == len(tail) - 1 and attempts[1]["result"] == "recovery_native_budget"
            check(
                row["outcome"] in {"reached", "stopped"} or (at_budget and row["outcome"] == "budget"),
                "invalid Hint outcome",
            )
            lines.append("  " + json.dumps(row["action"]) + " → " + row["outcome"])
        return _memory(c, tokenizer, lines)

    def distill(_):
        # The funnel classifies a ValueError as invalid model text. A broken
        # excerpt must instead fail the replay even when the route is invalid.
        try:
            compressed.append(prepare_memory())
        except (ValueError, TypeError, KeyError) as exc:
            raise InvalidExcerpt(str(exc)) from exc
        if compressed[-1] is None:
            raise ValueError("student_skill_invalid")
        return compressed[-1]

    def suggest():
        check(hint is not None, "missing Hint stage")
        lines.append(hint)
        return hint

    try:
        status, recorded = recovery_funnel(lambda: None, attempt, suggest, distill, retry_statuses=RETRY)
    except InvalidExcerpt as exc:
        raise ValueError(str(exc)) from exc
    check(list(recorded) == stages and bool(compressed) == (c is not None), "inconsistent funnel")
    check(status in {"terminal", "student_skill_invalid", "escalated"}, "unexpected collection status")
    if status == "student_skill_invalid":
        check(compressed == [None] and example["quality_review"] == "invalid_memory", "invalid Skill")
        return None
    check(example.get("steps") and example["steps"][0]["state"] == started[0], "success anchor changed")
    lines.append("Restored anchor " + json.dumps(started[0]))
    return "takeover" if status == "escalated" else stages[-1]


def trace(example, tokenizer=None):
    """Check a diagnostic projection. No claims about private frames or physical success are inferred."""
    lines = [example["sample"], public(example["task"])]
    check(example["training_published"] is False, "diagnostic scope only")
    steps = example.get("steps", [])
    if example["scope"] == "offline_frozen_action":
        check(
            example["actions_unchanged"] is True and example["edits"] and "attempts" not in example,
            "expected a separate frozen-action projection",
        )
        for edit in example["edits"]:
            index = edit["step"]
            check(
                0 <= index < len(steps) and steps[index]["reflection"] == edit["revised"], "edit mismatch"
            )
            lines.append(f"R{index} {reflection(edit['original'])} → {edit['revised']}")
        stage = "takeover"
    else:
        check(example["scope"] == "diagnostic_excerpt", "unknown scope")
        stage = _attempts(example, tokenizer, lines)
    check(
        stage == example["successful_stage"]
        and example["native_success"] is bool(stage)
        and bool(steps) == bool(stage),
        "wrong success attribution",
    )
    if stage:
        for i, row in zip(range(-4, 0), example["anchor_history"], strict=True):
            _decision(row, i)
        for i, row in enumerate(steps):
            _decision(row, i, i == len(steps) - 1)
            lines.append(f"R{i} {row['reflection']} {json.dumps(row['action'])} → {row['outcome']}")
    if stage in {"tier0", "hint", "skill"}:
        check(
            example["quality_review"] == "native_only" and all(row["reflection"] == "" for row in steps),
            "student labels changed",
        )
    if "offline_review" in example:
        patch = example["offline_review"]
        check(
            stage in {"tier0", "hint", "skill"}
            and patch["step"] == 0
            and not steps[0]["reflection"]
            and patch["action_unchanged"] is True
            and patch["training_published"] is False,
            "offline patch",
        )
        lines.append("Separate offline R0 " + reflection(patch["reflection"]))
    lines.append(f"Outcome {stage or 'student_skill_invalid'} / {example['quality_review']} / review only")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, help="Verify token counts and reproduce memory text")
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.checkpoint) if args.checkpoint else None
    print(
        "Rebuilding memory with verified tokenizer"
        if tokenizer
        else "Structure only. Token counts recorded."
    )
    for path in args.paths:
        print(trace(read(path), tokenizer))


if __name__ == "__main__":
    main()
