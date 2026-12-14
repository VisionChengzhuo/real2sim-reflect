from pathlib import Path

import pytest

from real2sim_reflect.active_context import preview
from real2sim_reflect.io import read
from real2sim_reflect.recovery_trace import motion, terminal_label, trace
from real2sim_reflect.teacher_trace import replay_prefix

ROOT = Path(__file__).resolve().parents[1] / "examples/trajectories/sft2/recovered-skills"


def example(name="cheese-regrasp"):
    return read(ROOT / (name + ".json"))


def test_excerpts():
    summary = {}
    for f in ROOT.glob("*.json"):
        sample = read(f)
        result = trace(sample)
        assert sample["memory"] in result
        assert sample["failed_student_memory"] in result
        assert sample["sample"] == f.stem
        summary[f.stem] = (
            sum(r["executed"] for r in sample["compression"].values()),
            sum(r["omitted"] for r in sample["compression"].values()),
            len(sample["verified_steps"]),
            sample["focus"],
            sample["terminal_label"],
        )
    assert summary == {
        "cheese-regrasp": (84, 18, 21, 14, "open_clear"),
        "plate-edge": (75, 0, 7, 0, "open_clear"),
        "drawer-reopen": (67, 2, 14, 7, "residual_contact"),
        "plate-push": (74, 5, 3, 0, "push_contact"),
    }


def test_first_valid_prefix_is_exact():
    v = example()
    assert not preview(v, "tier0", 6)["removed"]
    old = preview(v, "tier0", 7)
    assert old["window"] == [1, 2, 3, 6] and old["removed"] == [4, 5]
    assert old["after_lines"][-3:] == old["before"][-3:]
    # Hidden future action, terminal state, review and skill must not affect a live decision.
    v["observed_failures"]["tier0"]["steps"][7]["action"] = None
    v["observed_failures"]["tier0"]["steps"][8] = None
    v["compression"]["tier0"]["terminal"] = None
    v["verified_steps"] = v["lesson"] = v["checks"] = None
    assert preview(v, "tier0", 7) == old


def test_stalls_survive_and_wrist_can_veto():
    v = example()
    assert v["compression"]["hint"]["protected"]
    assert not v["compression"]["hint"]["events"]
    for a in range(6, 32):
        assert not preview(v, "hint", a)["removed"]
    other = example("plate-edge")
    front, wrist = other["compression"]["tier0"]["comparisons"][0][2]
    assert front[0] < 3 < wrist[0] and front[1] < 16 < wrist[1]
    assert not preview(other, "tier0", 6)["removed"]


def test_missing_and_wrong_order_evidence_fail_closed():
    v = example()
    c = v["compression"]["tier0"]
    del c["comparisons"][0]
    with pytest.raises(ValueError, match="camera comparison"):
        replay_prefix(v["observed_failures"]["tier0"], c, 7)


def test_edits_do_not_change_actions():
    v = example("drawer-reopen")
    assert v["reflection_edits"] == {"7": "replace"}
    assert "偏前" in v["collected_responses"][7]["reflection"]
    assert "偏前" not in v["verified_steps"][7]["reflection"]
    assert v["verified_steps"][7]["action"]["gripper"]["width"] == 7.8
    v["collected_responses"][7]["action"]["gripper"]["width"] = 7.7
    with pytest.raises(ValueError, match="changed action"):
        trace(v)


def test_delivery_and_contact_are_independent():
    status = dict(native_done=True, target_touched=True, target_held=False)
    assert terminal_label("pick", {"open_command": 4}, status) == "open_still_in_contact"
    assert terminal_label("pick", {}, status) == "residual_contact"
    clear = dict(status, target_touched=False)
    assert terminal_label("pick", {}, clear) == "detached_without_open"
    with pytest.raises(ValueError, match="inconsistent grasp"):
        terminal_label("pick", {}, dict(clear, target_held=True))


def test_observed_lift_and_carry():
    v = example()
    s = v["verified_steps"]
    assert motion(s, 14, "pick") == {"close": 16, "lift": 17, "carry": 18, "lower": 19, "open_command": 20}
    s[18]["state"]["arm"]["z"] = s[17]["state"]["arm"]["z"]
    with pytest.raises(ValueError, match="observed lift"):
        motion(s, 14, "pick")


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("focus", 10),
        ("online_omissions", 18),
        ("injected_in_source", True),
        ("training_published", True),
        ("reflection_edits", {}),
        ("terminal_label", "still_held"),
        ("abstain_if", ""),
        ("memory", ""),
        ("tokens", 61),
        ("interaction", "push"),
    ],
)
def test_reject_altered_claims(key, bad):
    v = example()
    v[key] = bad
    with pytest.raises(ValueError):
        trace(v)


@pytest.mark.parametrize("key", ["protected", "protection", "retained", "events"])
def test_reject_altered_observer(key):
    v = example()
    v["compression"]["hint" if key == "protected" else "tier0"][key] = [] if key != "protection" else None
    with pytest.raises(ValueError):
        trace(v)


def test_guide_counts_and_links():
    guide = (ROOT / "README.md").read_text()
    failed = omitted = kept = nonempty = 0
    for f in ROOT.glob("*.json"):
        case = read(f)
        count = sum(v["executed"] for v in case["compression"].values())
        skip = sum(v["omitted"] for v in case["compression"].values())
        teacher = len(case["verified_steps"])
        assert f"]({f.name}) | {count} → {count - skip} | {teacher} |" in guide
        failed += count
        omitted += skip
        kept += teacher
        nonempty += len(case["critical"])
    assert f"{failed} 步学生失败历史，离线折叠 {omitted} 步" in guide
    assert f"{kept} 步教师动作完整保留，{nonempty} 条非空反思" in guide
    assert example()["memory"] in guide
    for part in guide.split("](")[1:]:
        dest = part.split(")", 1)[0].split("#", 1)[0]
        assert (ROOT / dest).is_file()
