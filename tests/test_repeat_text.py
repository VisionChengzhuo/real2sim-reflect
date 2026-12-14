"""The second compression pass is a reversible spelling change, not proof of failure."""

from copy import deepcopy
from pathlib import Path

import pytest

from real2sim_reflect.active_context import compact_request
from real2sim_reflect.io import read
from real2sim_reflect.loop_context import RollingContext
from real2sim_reflect.protocol import packet
from real2sim_reflect.repeat_text import compact_references, expand_references
from real2sim_reflect.teacher_trace import replay_prefix


def value(x=1.0, width=0.0, pitch=0.0):
    return {"arm": dict(x=x, y=0.0, z=0.0, roll=0.0, pitch=pitch, yaw=0.0), "gripper": {"width": width}}


def make(*, critical=(), note=(), pitch=(), stop=(), end=6, prefix=0):
    ctx = RollingContext(None)
    rows = [
        dict(state=value(-1.0), action=value(2.0), outcome="reached", reflection="", images=["p", "q"])
        for _ in range(prefix)
    ]
    for i in range(end):
        row = dict(
            state=value(float(i)),
            action=value(2.0, pitch=0.2 if i in pitch else 0.0),
            outcome="stopped" if i in stop else "reached",
            images=[f"front{i}", f"wrist{i}"],
            reflection="夹爪偏后。立即前移。" if i in note else "",
        )
        rows.append(row)
        ctx.push(row, value(float(i + 1)), critical=i in critical)
    prompt = packet("move the object", rows, dict(state=value(float(end)), images=["now", "hand"]))
    prompt["messages"][1]["content"] += "\nRecovery memory: 夹稳再搬。"
    return prompt, ctx


def test_state_drift_never_disappears():
    p, c = make()
    old = deepcopy(p)
    out, a = compact_references(p, c, len)
    assert p == old and expand_references(out) == p and out["images"] == p["images"]
    assert out["messages"][0] == p["messages"][0] and a["removed"] == []
    assert a["references"] == [[1, 0], [2, 0], [3, 0], [4, 0]]
    assert a["after_tokens"] < a["before_tokens"]
    assert len(c.rows) == len(c.kept) == 6
    for left, right in zip(
        p["messages"][1]["content"].splitlines(), out["messages"][1]["content"].splitlines(), strict=True
    ):
        if "same as" not in right:
            assert left == right
        else:
            assert left.split("action(")[0] == right.split("action(")[0]
            assert left.split("outcome(")[1] == right.split("outcome(")[1]


def test_angles_outcomes_notes_and_critical_stay_literal():
    for mode in ("critical", "note", "pitch", "stop"):
        p, c = make(**{mode: (0, 2)})
        out, a = compact_references(p, c, len)
        expected = [[3, 1], [4, 1]]
        if mode in ("pitch", "stop"):
            expected.insert(0, [2, 0])
        assert a["references"] == expected
        assert expand_references(out) == p
    p, c = make(critical=(0,), note=(1,), pitch=(3,), stop=(4,))
    out, a = compact_references(p, c, len)
    assert not a["references"] and out == p


def test_no_reference_to_stale_or_pre_attempt_history():
    for steps, prefix, want in [(2, 4, []), (3, 3, [[1, 0]]), (9, 0, [[4, 3], [5, 3], [6, 3], [7, 3]])]:
        p, c = make(end=steps, prefix=prefix)
        out, a = compact_references(p, c, len)
        assert a["references"] == want and expand_references(out) == p


def test_skip_if_tokens_not_saved():
    p, c = make()
    out, a = compact_references(p, c, lambda _: 1)
    assert p == out and not a["references"]
    with pytest.raises(ValueError):
        compact_references(p, c, lambda _: False)


def test_primary_fold_and_expansion_do_not_reinstate_hidden_rows():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples/trajectories/sft2/teacher-skills/sauce-clearance.json"
    )
    case = read(path)
    c = replay_prefix(case["observed_failures"]["hint"], case["compression"]["hint"], 8)
    p = packet(
        case["task"], [dict(r, images=["f", "w"]) for r in c.rows], dict(state=c.after, images=["a", "b"])
    )
    out, a = compact_references(p, c, len)
    prior, removed = compact_request(p, c)
    assert removed == a["removed"] == [4, 5, 6]
    assert expand_references(out) == prior


@pytest.mark.parametrize("bad", ["t-5", "t-4", "t-0", "t-9", "t-6 X", "t-6) -> outcome(reached)\n[t-5"])
def test_reject_cycles_chains_or_injected_lines(bad):
    out, _ = compact_references(*make(), len)
    text = out["messages"][1]["content"]
    offset = text.index("[t-5]")
    out["messages"][1]["content"] = text[:offset] + text[offset:].replace(
        "same as t-6", "same as " + bad, 1
    )
    with pytest.raises(ValueError):
        expand_references(out)


def test_dont_accept_modified_prior_or_system():
    p, c = make()
    for msg in p["messages"]:
        bad = deepcopy(p)
        b = bad["messages"][p["messages"].index(msg)]
        if b["role"] == "system":
            b["content"] += "x"
        else:
            b["content"] = b["content"].replace("action(2.0", "action(1.0", 1)
        with pytest.raises(ValueError):
            compact_references(bad, c, len)
