"""Check the exact history the next turn can see, independently of final success."""

from copy import deepcopy
from pathlib import Path

import pytest

from real2sim_reflect.active_context import compact_request, preview
from real2sim_reflect.io import read
from real2sim_reflect.loop_context import RollingContext
from real2sim_reflect.protocol import packet
from real2sim_reflect.teacher_trace import replay_prefix

GALLERY = Path(__file__).resolve().parents[1] / "examples/trajectories/sft2/teacher-skills"


def sauce():
    return read(GALLERY / "sauce-clearance.json")


def request(after=8):
    case = sauce()
    attempt = case["observed_failures"]["hint"]
    context = replay_prefix(attempt, case["compression"]["hint"], after)
    rows = [dict(r, images=[f"front{i}", f"wrist{i}"]) for i, r in enumerate(context.rows)]
    prompt = packet(case["task"], rows, {"state": context.after, "images": ["now", "hand"]})
    prompt["messages"][1]["content"] += "\nRecovery suggestion: 抬高再后移。"
    return prompt, context


def test_no_lookahead_or_lesson_leakage():
    case = sauce()
    result = preview(case, "hint", 8)
    assert result["removed"] == [4, 5, 6] and result["window"] == [2, 3, 7]
    attempt = case["observed_failures"]["hint"]
    del attempt["steps"][9:]
    attempt["steps"][8] = {"state": attempt["steps"][8]["state"]}
    del attempt["status"], attempt["success"]
    case["compression"]["hint"] = {
        "comparisons": [p for p in case["compression"]["hint"]["comparisons"] if p[1] <= 8]
    }
    assert (
        preview({"observed_failures": {"hint": attempt}, "compression": case["compression"]}, "hint", 8)
        == result
    )


def test_keep_next_observation_and_latest_outcome():
    prompt, context = request()
    before = deepcopy(prompt)
    history = context.current()
    out, removed = compact_request(prompt, context)
    assert prompt == before and history == context.current()
    assert out["images"] == ["front7", "wrist7", "now", "hand"] and removed == [4, 5, 6]
    assert out["messages"][0] == prompt["messages"][0]
    text = out["messages"][1]["content"]
    assert [line.split()[0] for line in text.splitlines() if line.startswith("[t-")] == [
        "[t-6]",
        "[t-5]",
        "[t-1]",
    ]
    assert text.split("Previous front")[1] == before["messages"][1]["content"].split("Previous front")[1]
    assert len(context.rows) == 8


def test_no_edit_before_trigger_after_window_or_at_takeover():
    for n in (6, 7, 13):
        prompt, context = request(n)
        assert compact_request(prompt, context) == (prompt, [])
    rows = [dict(r, images=["front", "wrist"]) for r in context.rows[:4]]
    first = packet("Pick the can", rows, rows[-1], takeover=True)
    assert len(first["images"]) == 10
    assert compact_request(first, RollingContext(None)) == (first, [])


@pytest.mark.parametrize(
    "a,b",
    [("[t-2]", "[t-3]"), ("outcome(reached)", "outcome(stopped)"), ("Current state:", "Future state:")],
)
def test_reject_changed_prompt(a, b):
    prompt, context = request()
    user = prompt["messages"][1]
    user["content"] = user["content"].replace(a, b)
    with pytest.raises(ValueError):
        compact_request(prompt, context)


def test_critical_or_unverified_step_never_drops():
    prompt, context = request()
    context.protected.add(5)
    with pytest.raises(ValueError, match="unverified omission"):
        compact_request(prompt, context)
    prompt, context = request()
    context.events.clear()
    with pytest.raises(ValueError, match="unverified omission"):
        compact_request(prompt, context)


def test_complete_windows_and_original_log():
    total = changed = removed = 0
    for path in GALLERY.glob("*.json"):
        case = read(path)
        for tier, attempt in case["observed_failures"].items():
            for after in range(6, len(attempt["steps"])):
                sample = preview(case, tier, after)
                assert sample["window"][-1] == after - 1
                assert sorted(sample["removed"] + sample["window"]) == list(range(after - 6, after))
                assert all(not attempt["steps"][i]["reflection"] for i in sample["removed"])
                total += 1
                changed += bool(sample["removed"])
                removed += len(sample["removed"])
    assert (total, changed, removed) == (498, 98, 225)
