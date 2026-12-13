import copy
import json

import pytest

from real2sim_reflect.protocol import ARM, canonical
from real2sim_reflect.release_plans import alternatives, split_placement, withdraw


def trajectory(n):
    return [
        dict(
            state={"gripper": {"width": 5.2}},
            action={"arm": {k: float(i + 1) if k == "z" else 0.0 for k in ARM}, "gripper": {"width": 0.0}},
        )
        for i in range(n)
    ]


@pytest.mark.parametrize("size", [6, 7, 12, 13, 14])
def test_release_edits_are_unique_and_bounded(size):
    steps = trajectory(size)
    saved = copy.deepcopy(steps)
    seen = set()
    for index, actions in alternatives(steps):
        assert len(actions) in {size, size + 1} and len(actions) <= 14
        assert index >= max(3, size - 3)
        assert actions[:index] == [s["action"] for s in saved[:index]]
        assert actions[-1]["gripper"]["width"] >= 0
        assert [a["gripper"]["width"] for a in actions if a["gripper"]["width"]] != []
        key = json.dumps([canonical(a) for a in actions])
        assert key not in seen
        seen.add(key)
    assert seen and steps == saved


def test_terminal_grasp_is_never_turned_into_release():
    items = trajectory(8)
    items[-1]["action"]["gripper"]["width"] = -3.1
    assert list(alternatives(items)) == []
    items = trajectory(12)
    items[-2]["action"]["gripper"]["width"] = -2.0
    assert all(k == 11 for k, _ in alternatives(items))


def test_match_controls_for_both_source_and_suite_counts():
    from collections import Counter

    from real2sim_reflect.curate import HDF_QUOTA, NATIVE_QUOTA, matched

    def row(suite, i, family):
        uid = f"{family}-{suite}-{i}"
        return dict(
            trajectory=uid,
            start=uid,
            reset=uid,
            success=True,
            task=i % 10,
            suite=suite,
            family=family,
            terminal_motor=1,
            terminal_width=1,
            finger_contacts=0,
            command_ends_closed=False,
        )

    rows = [row(s, i, "astra") for s, n in NATIVE_QUOTA.items() for i in range(n)]
    rows.extend(row(s, i, "hdf") for s, n in HDF_QUOTA.items() for i in range(n + 10))
    chosen = matched(rows)
    assert matched(list(reversed(rows))) == chosen
    for group, counts in (("hdf", HDF_QUOTA), ("astra", NATIVE_QUOTA)):
        assert Counter(r["suite"] for r in chosen if r["family"] == group) == counts
    assert len({(r["suite"], r["task"]) for r in chosen}) == 40
    with pytest.raises(ValueError, match="duplicate"):
        matched(rows + [rows[0]])
    with pytest.raises(ValueError, match="native counts"):
        matched(rows[1:])
    for r in rows[:81]:
        r["finger_contacts"] = 1
    with pytest.raises(ValueError, match="uncertain"):
        matched(rows)


@pytest.mark.parametrize("value", [0.0, 7.528699885739343e-16, -7e-16, float("nan"), float("inf")])
def test_integrator_roundoff_cannot_prove_release(value):
    from real2sim_reflect.terminal import open_and_clear

    assert not open_and_clear(value, 4.0, 0)
    assert not open_and_clear(1.0, value, 0)
    assert not open_and_clear(1.0, 3.0, 1)
    assert open_and_clear(0.25, 2.7, 0)


def test_preserve_approach_and_add_hover_for_downward_place():
    steps = trajectory(8)
    steps[-1]["action"]["arm"]["z"] = -8.0
    raw = copy.deepcopy(steps)
    moves = list(alternatives(steps))
    assert any(i == 7 and t[-1]["arm"]["z"] == 0.0 and t[-1]["gripper"]["width"] > 0 for i, t in moves)
    assert raw == steps
    steps[-1]["action"]["gripper"]["width"] = 2.8
    assert any(
        i == 6 and t[-1]["arm"]["z"] == -8.0 and t[-2]["arm"]["z"] > 7.0 for i, t in alternatives(steps)
    )


@pytest.mark.parametrize("n", [6, 8, 13, 14])
def test_split_preserves_prefix_and_opens_only_at_destination(n):
    steps = trajectory(n)
    steps[-3]["action"]["gripper"]["width"] = -7.0
    steps[-1]["action"]["arm"].update(x=0.8, z=-5.0)
    original = copy.deepcopy(steps)
    seen = {tuple(canonical(a) for a in seq) for _, seq in alternatives(steps)}
    proposals = list(split_placement(steps))
    assert 0 < len(proposals) <= 50 and steps == original
    for first, seq in proposals:
        assert 6 <= len(seq) <= 14 and first == len(seq) - 2 and first > n - 3
        assert seq[:first] == [s["action"] for s in original[:first]]
        assert seq[-2]["gripper"]["width"] == 0 and any(seq[-2]["arm"].values())
        assert seq[-1]["gripper"]["width"] == 2.8 and not any(seq[-1]["arm"].values())
        signature = tuple(canonical(a) for a in seq)
        assert signature not in seen
        seen.add(signature)
    assert list(split_placement(steps)) == proposals


def test_split_rejects_terminal_grasp_no_grasp_and_already_open():
    steps = trajectory(10)
    assert not list(split_placement(steps))
    steps[-1]["action"]["gripper"]["width"] = -1.0
    assert not list(split_placement(steps))
    steps[-1]["action"]["gripper"]["width"] = 0.0
    steps[-3]["action"]["gripper"]["width"] = -4.0
    steps[-2]["action"]["gripper"]["width"] = 4.0
    assert not list(split_placement(steps))
    steps[-2]["action"]["gripper"]["width"] = -3.0
    assert {i for i, _ in split_placement(steps)} == {9}
    steps[-1]["state"]["gripper"]["width"] = 8.0
    assert not list(split_placement(steps))


def carry_example(n):
    steps = trajectory(n)
    for step in steps:
        step["state"]["arm"] = dict.fromkeys(ARM, 0.0)
    steps[-3]["action"]["gripper"]["width"] = -7.5
    steps[-2]["action"]["arm"].update(x=12.0, y=-3.3, z=-5.0)
    steps[-1]["state"]["arm"].update(x=9.5, y=-2.0, z=-3.0)
    steps[-1]["action"]["arm"].update(x=0.6, y=-1.3, z=-0.5)
    return steps


@pytest.mark.parametrize("size", [6, 7, 12, 13, 14])
def test_withdraw_uses_observed_position_and_preserves_grasp(size):
    steps = carry_example(size)
    prior = copy.deepcopy(steps)
    options = list(withdraw(steps))
    assert options == list(withdraw(steps)) and prior == steps
    assert 0 < len(options) <= 48
    signatures = set()
    for first, actions in options:
        assert 6 <= len(actions) == first + 2 <= 14
        assert actions[:first] == [s["action"] for s in steps[:first]]
        assert first > size - 3
        carry, retreat = actions[-2:]
        assert any(carry["arm"].values()) and carry["gripper"]["width"] == 0
        assert retreat["gripper"]["width"] == 2.8 and retreat["arm"]["z"] > 0
        for axis in ("x", "y"):
            start = steps[first]["state"]["arm"][axis]
            end = steps[-1]["state"]["arm"][axis] + steps[-1]["action"]["arm"][axis]
            assert start + carry["arm"][axis] + retreat["arm"][axis] == pytest.approx(end)
        signatures.add(tuple(map(canonical, actions)))
    assert len(signatures) == len(options)
    assert any(first == size - 2 and seq[-2]["arm"]["z"] == 0.5 for first, seq in options)


@pytest.mark.parametrize("size", [0, 3, 5, 15])
def test_withdraw_rejects_out_of_range_sources(size):
    assert not list(withdraw(trajectory(size)))


def test_withdraw_keeps_rotation_opening_and_terminal_grasp_intact():
    steps = carry_example(8)
    steps[-1]["action"]["arm"]["yaw"] = 0.1
    assert not list(withdraw(steps))
    steps[-1]["action"]["arm"]["yaw"] = 0.0
    steps[-1]["action"]["gripper"]["width"] = -2.0
    assert not list(withdraw(steps))
    steps[-1]["action"]["gripper"]["width"] = 0.0
    steps[-2]["action"]["gripper"]["width"] = 2.0
    assert not list(withdraw(steps))
    steps[-2]["action"]["gripper"]["width"] = 0.0
    steps[-3]["action"]["gripper"]["width"] = 0.0
    assert not list(withdraw(steps))
    steps[-3]["action"]["gripper"]["width"] = -2.0
    for step in steps[-2:]:
        step["state"]["gripper"]["width"] = 8.0
    assert not list(withdraw(steps))
