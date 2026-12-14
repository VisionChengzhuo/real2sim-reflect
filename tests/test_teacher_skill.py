"""Regression tests for verified takeovers, the two-view veto and later-use memory."""

from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

from real2sim_reflect.io import read
from real2sim_reflect.loop_context import (
    ObservedAttempt,
    RollingContext,
    VisualMatch,
    difference,
    thumbnail,
)
from real2sim_reflect.teacher_skill import (
    CycleDetector,
    Lesson,
    after_takeover,
    alignment,
    compact_attempt,
    fingerprint,
)
from real2sim_reflect.teacher_trace import replay_attempt, trace

GALLERY = Path(__file__).resolve().parents[1] / "examples/trajectories/sft2/teacher-skills"


def case(name="sauce-clearance"):
    return read(GALLERY / (name + ".json"))


def emit(sample, tokenizer, **overrides):
    f, s = sample["observed_failures"], sample["verified_steps"]
    v = dict(sample["checks"], source_hash=fingerprint([f, s]))
    v.update(overrides)
    return after_takeover(
        f, s, Lesson(**sample["lesson"]), critical=sample["critical"], verdict=v, tokenizer=tokenizer
    )


class FixedLength:
    def __init__(self, n):
        self.n = n

    def encode(self, _text, *, add_special_tokens):
        assert not add_special_tokens
        return range(self.n)


def test_gallery():
    paths = sorted(GALLERY.glob("*.json"))
    assert len(paths) == 12
    for path in paths:
        entry = read(path)
        assert entry["sample"] == path.stem
        assert "review only" in trace(entry)
        assert "preview only" in trace(entry, FixedLength(entry["tokens"]))
        assert not entry["injected_in_source"] and not entry["training_published"]
        assert all("..." not in field for field in entry["lesson"].values())


def test_real_prompt_before_and_after():
    sample = case()
    original = deepcopy(sample)
    entry = emit(sample, FixedLength(59))
    assert not entry["training_published"] and not entry["live_injection"]
    assert sample == original
    assert "液面" in sample["rejected_student_memory"] and "液面" not in entry["memory"]
    assert entry["critical"] == [{"step": 0, "moves": ["抬升"]}]
    assert sample["verified_steps"][0]["action"]["arm"]["x"] == 0
    assert sample["verified_steps"][1]["action"]["arm"]["x"] < 0
    # The old action-only count is a diagnostic, not permission to omit 15 rows.
    assert entry["pose_only_diagnostic"]["hint"]["omitted"] == 15
    assert entry["retained_failure_context"]["hint"]["omitted"] == 0
    step = replay_attempt(sample["observed_failures"]["hint"], sample["compression"]["hint"])
    assert step["events"][0] == {"after": 8, "start": 0, "period": 4, "omitted": [4, 5, 6]}
    assert step["omitted"] == 6
    assert step["retained"][-4:] == [16, 17, 18, 19]


def test_second_critical_response_is_not_the_opening_correction():
    s = case("rim-second-miss")
    assert s["focus"] == 4
    assert "左移" in alignment(s["verified_steps"][0])
    assert alignment(s["verified_steps"][4]) == ["右移", "张开夹爪"]
    s["verified_steps"][4]["reflection"] = s["verified_steps"][0]["reflection"]
    with pytest.raises(ValueError, match="contradicts"):
        trace(s)


def test_lost_grasp_no_repetitions():
    s = case("bottle-slip")
    assert s["critical"] == [0, 2, 4, 8]
    assert s["focus"] == 8
    assert all(not item["events"] for item in s["compression"].values())
    assert "滑脱" in trace(s)


@pytest.mark.parametrize(
    "bad", ["train_only", "terminal_replayed", "review_pass", "batch_pass", "risk_clear"]
)
def test_review_gates(bad):
    with pytest.raises(ValueError, match=bad):
        emit(case(), FixedLength(52), **{bad: False})


@pytest.mark.parametrize(
    "bad", ["文字…", "…", "对象...", "偏前一厘米", "约2mm", "偏高\n张开", "qpos", "", "　"]
)
def test_unsafe_lesson(bad):
    s = case()
    s["lesson"]["when"] = bad
    with pytest.raises(ValueError):
        emit(s, FixedLength(50))


@pytest.mark.parametrize("n", [39, 61])
def test_no_padding_or_truncation(n):
    with pytest.raises(ValueError, match="rewrite"):
        emit(case(), FixedLength(n))


@pytest.mark.parametrize(
    "mutation",
    [
        lambda x: x["observed_failures"]["hint"].update(success=True),
        lambda x: x["observed_failures"].pop("tier0"),
        lambda x: x["observed_failures"]["skill"].update(status="student_protocol_failure"),
        lambda x: x["observed_failures"]["hint"]["steps"][0]["state"]["arm"].update(x=1.0),
        lambda x: x["verified_steps"][0].update(reflection=""),
        lambda x: x["verified_steps"][-1].update(outcome="reached"),
        lambda x: x["verified_steps"][1].update(outcome="done"),
        lambda x: x["verified_steps"][0]["action"]["arm"].update(z=-10),
        lambda x: x["verified_steps"][0]["action"]["arm"].update(x=2),
        lambda x: x["verified_steps"][0].update(private="extra"),
        lambda x: x["verified_steps"][4]["action"]["arm"].update(z=-5),
        lambda x: x["compression"]["hint"]["comparisons"].pop(0),
        lambda x: x["compression"]["hint"]["retained"].pop(),
        lambda x: x.update(focus=1),
        lambda x: x.update(injected_in_source=True),
        lambda x: x.update(training_published=True),
    ],
)
def test_invalid_or_inconsistent_evidence(mutation):
    s = case()
    mutation(s)
    with pytest.raises(ValueError):
        trace(s)


def test_evidence_binding():
    with pytest.raises(ValueError, match="sequence changed"):
        emit(case(), FixedLength(55), source_hash="bad")


def test_after_done_or_unexecuted_step():
    data = case()["verified_steps"]
    detector = CycleDetector()
    assert detector.push(data[-1], data[-1]["state"]) is None
    with pytest.raises(ValueError, match="ended"):
        detector.push(data[0], data[1]["state"])
    with pytest.raises(ValueError, match="failure"):
        compact_attempt([], status="turn_limit")
    with pytest.raises(ValueError, match="success"):
        compact_attempt(data, status="turn_limit")


def test_repeated_actions_progress_and_causal_visibility():
    data = case()["observed_failures"]["hint"]["steps"]
    marks = []

    def compare(a, b):
        assert a < b <= count  # no future observations exist
        marks.append((a, b))
        return [(0.0, 0.0), (0.0, 0.0)]

    c = RollingContext(compare)
    for count, row in enumerate(data[:8], start=1):
        event = c.push(row, data[count]["state"])
        if count < 8:
            assert event is None and not marks
    assert event["after"] == 8 and marks[-1] == (4, 8)
    assert c.kept == [0, 1, 2, 3, 7]
    with pytest.raises(ValueError, match="discontinuous"):
        c.push(data[3], data[4]["state"])


def test_do_not_hide_reflection_motion_or_budget():
    for flag in ("wrist", "front", "missing", "reflected", "changed_pose", "budget", "outcome"):
        rows = case()["observed_failures"]["hint"]["steps"]
        if flag == "reflected":
            rows[5]["reflection"] = "闭合时没有抓住碗沿。"
        if flag == "changed_pose":
            rows[5]["state"]["arm"]["x"] += 1.0
        if flag == "budget":
            rows[7]["outcome"] = "budget"
        if flag == "outcome":
            rows[6]["outcome"] = "stopped"
        scores = [(0, 25 if flag == "front" else 0), (10 if flag == "wrist" else 0, 0)]
        c = RollingContext(None if flag == "missing" else lambda i, j, s=scores: s)
        for i in range(8):
            assert c.push(rows[i], rows[i + 1]["state"]) is None
        assert c.kept == list(range(8))


def test_small_visible_object_change_blocks_omission():
    a = Image.new("RGB", (128, 128), "white")
    b = a.copy()
    b.paste("black", (0, 0, 8, 8))
    same = difference([a, a], [a, a])
    moved = difference([a, a], [a, thumbnail(b)])
    assert VisualMatch().accepts(same)
    assert moved[1][0] < 3 and moved[1][1] > 16
    assert not VisualMatch().accepts(moved)
    assert not VisualMatch().accepts(None)
    with pytest.raises(ValueError, match="front and wrist"):
        difference([a], [b])


def test_camera_observer_can_be_used_during_a_real_attempt():
    sample = case()
    failures, verified = sample["observed_failures"], sample["verified_steps"]
    hint = failures["hint"]
    obs = [Image.new("RGB", (256, 256), color) for color in ("white", "red")]
    # Simulated equal camera pairs isolate the temporal behavior for this unit test.
    tracker = ObservedAttempt(obs)
    rows = hint["steps"]
    for i, step in enumerate(rows):
        obs_next = rows[i + 1]["state"] if i + 1 < len(rows) else sample["compression"]["hint"]["terminal"]
        event = tracker.observe(step, obs_next, obs)
        if i == 7:
            assert event["omitted"] == [4, 5, 6]
            event["omitted"].clear()
            view = tracker.snapshot()
            assert view["events"][0]["omitted"] == [4, 5, 6]
            assert view["latest_state"] == obs_next
            view["rows"].clear()
            assert len(tracker.snapshot()["rows"]) == 5
    expected = tracker.failed(hint)
    assert expected["retained"][-1] == len(rows) - 1
    assert expected["rows"] == [rows[i] for i in expected["retained"]]
    verdict = dict(sample["checks"], source_hash=fingerprint([failures, verified]))
    result = after_takeover(
        failures,
        verified,
        Lesson(**sample["lesson"]),
        critical=sample["critical"],
        verdict=verdict,
        tokenizer=FixedLength(59),
        observers={"hint": tracker},
    )
    assert result["retained_failure_context"]["hint"] == expected
    assert result["retained_failure_context"]["skill"]["omitted"] == 0
    with pytest.raises(ValueError, match="history changed"):
        tracker.failed(failures["skill"])
    with pytest.raises(ValueError, match="successful tier"):
        tracker.failed(dict(hint, success=True))


@pytest.mark.parametrize("reason", ["critical", "no_wrist", "moved", "no_initial"])
def test_never_omit_a_key_observation(reason):
    img = Image.new("RGB", (128, 128), "black")
    pair = [img, img]
    rows = case()["observed_failures"]["hint"]["steps"]
    tracker = ObservedAttempt(pair if reason != "no_initial" else None)
    for i, step in enumerate(rows[:8]):
        views = pair
        if i == 6 and reason == "no_wrist":
            views = [img, None]
        if i == 6 and reason == "moved":
            views = [img, Image.new("RGB", (128, 128), "red")]
        assert (
            tracker.observe(step, rows[i + 1]["state"], views, critical=i == 5 and reason == "critical")
            is None
        )
    assert tracker.snapshot()["retained"] == list(range(8))


def test_guide_agrees_with_replay_files():
    guide = (GALLERY / "README.md").read_text()
    samples = [read(p) for p in GALLERY.glob("*.json")]
    failed = folded = teacher = 0
    for sample in samples:
        executed, omitted = (
            sum(item[name] for item in sample["compression"].values()) for name in ("executed", "omitted")
        )
        (summary,) = [
            line
            for line in guide.splitlines()
            if line.startswith("| [") and f"({sample['sample']}.json)" in line
        ]
        assert f"| {executed} → {executed - omitted} | {sample['tokens']} |" in summary
        failed += executed
        folded += omitted
        teacher += len(sample["verified_steps"])
    assert f"{failed} 步失败历史，折叠 {folded} 步，另有 {teacher} 步教师动作" in guide
    assert case()["memory"] in guide
    assert case("right-rim")["lesson"]["object"] == "盘边黑碗"
    assert "柜" not in case("right-rim")["memory"]
    assert "离桌" in case()["lesson"]["verify"]

    assert case("empty-stove")["lesson"]["object"] == "盘边黑碗"
    assert "灶" not in case("empty-stove")["memory"]
    assert "离桌" in case("onto-cabinet")["lesson"]["verify"]
    assert "离柜面" in case("off-cabinet")["lesson"]["verify"]
