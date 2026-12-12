import copy
import json

import pytest

from real2sim_reflect.benchmarks import budget
from real2sim_reflect.curate import released, select
from real2sim_reflect.export import successful
from real2sim_reflect.io import read, roster, write
from real2sim_reflect.promotion import stage_two
from real2sim_reflect.report import SIZES, SUITES, assess, compare
from real2sim_reflect.rl_split import split

TASKS = [(s, i) for s in sorted(SUITES) for i in range(10)]


def regular(failed):
    return {
        f"{n}-{trial}": dict(
            suite=s, task_id=t, success=n >= failed and trial == 1, decisions=10, valid=10, json_valid=10
        )
        for n, (s, t) in enumerate(TASKS)
        for trial in (1, 2)
    }


def test_gate_is_strict_and_cannot_drop_failed_trials():
    assert assess(regular(9))["eligible"]
    assert not assess(regular(10))["eligible"]
    assert not assess(regular(17))["criteria"]["success_at_least_30"]
    rows = regular(5)
    rows["3-1"].update(valid=1, json_valid=1)
    assert not assess(rows)["eligible"]
    rows.pop("3-1")
    with pytest.raises(ValueError):
        assess(rows)


def test_budget_does_not_count_a_late_success():
    steps = [
        dict(native_steps=60, generated=13, success=False),
        dict(native_steps=41, generated=14, success=True),
    ]
    assert budget(steps, 2, 100) == dict(success=False, native=100, decisions=2, generated=27)
    assert budget(steps, 2, 101)["success"]
    assert not budget(steps, 1, 500)["success"]


def test_paired_scene_identity():
    first = {"a": dict(success=True, reset_sha="x"), "b": dict(success=False, reset_sha="y")}
    other = copy.deepcopy(first)
    other["a"]["success"] = False
    assert compare(first, other) == dict(both=0, first_only=1, second_only=0, neither=1)
    other["a"]["reset_sha"] = "other"
    with pytest.raises(ValueError):
        compare(first, other)
    with pytest.raises(ValueError):
        compare(first, {})


def test_no_overwrite_or_repeated_cases(tmp_path):
    p = tmp_path / "record.json"
    write(p, {"success": True})
    with pytest.raises(FileExistsError):
        write(p, {"success": False})
    assert read(p)["success"] is True
    q = tmp_path / "list"
    for ids in (["a", "a"], ["../unsafe"], []):
        q.write_text("".join(json.dumps(dict(id=i)) + "\n" for i in ids))
        with pytest.raises(ValueError):
            roster(q)


def test_failed_proof_never_reads_training_files():
    with pytest.raises(ValueError, match="failed trajectory"):
        successful(dict(success=False))


def candidates():
    return [
        dict(
            suite=s,
            task=t,
            task_id=t,
            trial_id=j,
            start=f"{i}-{j}",
            reset=f"x{i}-{j}",
            initial_sha=f"{i}-{j}",
            trajectory=f"e{i}-{j}",
            success=True,
            terminal_motor=1.0,
            terminal_width=2.0,
            finger_contacts=0,
            command_ends_closed=False,
        )
        for i, (s, t) in enumerate(TASKS)
        for j in range(3)
    ]


def test_curation_exhausts_clean_cases_first_and_requires_opt_in():
    rows = candidates()
    for r in rows[:3]:
        r["finger_contacts"] = 1
    with pytest.raises(ValueError, match="release"):
        select(rows, 80)
    chosen = select(rows, 80, allow_uncertain=True)
    assert len(chosen) == 80 and sum(not released(x) for x in chosen) == 1
    assert select(rows[::-1], 80, allow_uncertain=True) == chosen
    assert len({(r["suite"], r["task"]) for r in chosen}) == 40
    rows[-1]["success"] = False
    with pytest.raises(ValueError):
        select(rows, 80, allow_uncertain=True)


def test_dataset_identity_and_holdout_checks():
    rows = candidates()
    train, dev = split(rows, {"holdout"})
    assert sum(len(p["trial_id"]) for p in train) == 80 and len(dev) == 40
    for a, b in zip(train, dev, strict=True):
        assert set(a["trial_id"]).isdisjoint(b["trial_id"])
        assert len(a["task_id"]) == len(a["suite"]) == 1
    with pytest.raises(ValueError):
        split(rows, {"0-0"})
    with pytest.raises(ValueError):
        split(rows + rows[:1], {"holdout"})


def test_stage_two_gate_checks_pairing_precision_and_gain():
    scores = {p: dict(roster_sha=p, success=10) for p in SIZES}
    rows = {p: {} for p in SIZES}
    rows["dynamic"]["x"] = dict(
        valid=6, decisions=6, overflow=0, reflections=5, reflection_turns=list(range(5)), trace_sha="hash"
    )
    evidence = [dict(panel="dynamic", case="x", trace_sha="hash", turn=n, correct=n < 4) for n in range(5)]
    base = (scores, rows)
    other = copy.deepcopy(base)
    with pytest.raises(ValueError):
        stage_two(base, other, evidence)
    other[0]["dynamic"]["success"] += 9
    stage_two(base, other, evidence)
    for bad in (
        [],
        evidence * 2,
        evidence[:-1],
        evidence[:4] + [dict(evidence[4], trace_sha="forged")],
        [dict(r, correct=False) for r in evidence],
    ):
        with pytest.raises(ValueError):
            stage_two(base, other, bad)
    other[0]["regular"]["success"] -= 1
    with pytest.raises(ValueError):
        stage_two(base, other, evidence)
