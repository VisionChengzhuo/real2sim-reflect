"""The four recorded failures and an earlier teacher completion must stay separate."""

from pathlib import Path

import pytest

from real2sim_reflect.io import read
from real2sim_reflect.teacher_skill import Lesson, alignment
from real2sim_reflect.transfer_trace import ARMS, FIELDS, inspect, preview, select_lesson

HERE = Path(__file__).parents[1] / "examples/trajectories/sft2/skill-transfer"


def case(name):
    return read(HERE / f"{name}.json")


def example_rules():
    rules = []
    for path in HERE.glob("*.json"):
        revision = read(path)["revision"]
        if revision:
            rules.append((revision["condition"], Lesson(**revision["lesson"])))
    return rules


def test_same_stove_advice_opposite_teacher_actions():
    left, right = case("stove-front"), case("stove-back")
    assert left["task"] == right["task"]
    assert left["transferred"] == right["transferred"]
    action = left["student"]["original"]["prefix"][0]["action"]
    assert all(c["student"][a]["prefix"][0]["action"] == action for c in (left, right) for a in ARMS)
    assert alignment(left["separate_review"]["first"]) == ["后移", "右移", "张开夹爪"]
    assert alignment(right["separate_review"]["first"]) == ["前移", "左移", "张开夹爪"]
    rules = example_rules()
    assert select_lesson(rules, left["visible"]) != select_lesson(rules, right["visible"])


def test_can_width_is_a_precondition():
    rules = example_rules()
    x, y = case("can-open"), case("can-closed")
    assert x["transferred"] == y["transferred"]
    assert dict(x["visible"], fingers="闭合") == y["visible"]
    assert "保持开爪" in select_lesson(rules, x["visible"]).instead
    assert "张开夹爪" in select_lesson(rules, y["visible"]).instead


@pytest.mark.parametrize("slot", FIELDS)
def test_abstain_if_uncertain(slot):
    rules = example_rules()
    visible = case("rim-low")["visible"]
    assert select_lesson(rules, visible)
    assert select_lesson(rules * 2, visible) is None
    assert select_lesson(rules, dict(visible, success=True)) is None
    visible[slot] = "不明"
    assert select_lesson(rules, visible) is None
    del visible[slot]
    assert select_lesson(rules, visible) is None


def test_preserve_negative_control():
    c = case("cabinet-edge")
    assert not c["separate_review"] and not c["revision"]
    assert select_lesson(example_rules(), c["visible"]) is None

    def get_z(key):
        return c["student"][key]["prefix"][0]["action"]["arm"]["z"]

    assert get_z("original") < 0 < get_z("teacher")
    assert all(not x["success"] for x in c["student"].values())


def test_repeat_with_only_observed_indices():
    c = case("stove-back")
    assert c["window"]["arm"] == "original"
    result = preview(c, len)
    assert result["removed"] == [18, 19]
    assert not c["student"]["original"]["actual_omissions"]
    assert "[t-1]" in result["after_text"] and "[t-2]" not in result["after_text"]
    c["window"]["comparisons"][-1]["scores"][1][1] = 17
    assert preview(c, len)["eligible"] == []
    c["window"]["comparisons"] = []
    assert preview(c, len)["eligible"] == []


def test_no_future_evidence():
    c = case("stove-back")
    c["window"]["comparisons"][-1]["observations"][1] += 1
    with pytest.raises(ValueError, match="future"):
        preview(c, len)


def test_only_reference_duplicated_motion():
    c = case("stove-front")
    obj = preview(c, len)
    assert obj["removed"] == [] and obj["references"] == [[4, 1], [5, 2]]
    assert obj["after_text"].count("[t-") == 6
    assert obj["after_text"].count("same as") == 2
    assert "same as" not in obj["before"]


def test_gallery_is_review_only():
    assert len(example_rules()) == 6
    for path in HERE.glob("*.json"):
        c = read(path)
        assert c["scope"] == "review_only" and not c["training_published"]
        assert not c["revised_skill_injected"]
        for a, attempt in c["student"].items():
            assert attempt["prefix"][0]["state"] == c["initial"]
            assert not attempt["success"] and not attempt["returned_reflections"]
            assert bool(attempt["asked_at"]) == (a in ("compact", "reflect"))
        if c["revision"]:
            assert alignment(c["separate_review"]["first"]) == c["revision"]["moves"]
            assert select_lesson(example_rules(), c["visible"]).text()
        result = preview(c, len)
        assert result["references"] == c["window"]["references"]
        assert result["removed"] == c["window"]["removed"]


@pytest.mark.parametrize("change", ["published", "future", "student", "action", "release", "summary"])
def test_reject_promotions_and_contradictions_before_tokenization(change):
    c = case("stove-front")
    if change == "published":
        c["training_published"] = True
    elif change == "future":
        c["student"]["compact"]["asked_at"].append(100)
    elif change == "student":
        c["student"]["reflect"]["success"] = True
    elif change == "action":
        c["separate_review"]["first"]["action"]["arm"]["x"] *= -1
    elif change == "release":
        c["separate_review"]["detached"] = True
    elif change == "summary":
        c["revision"]["condition"]["fingers"] = "全开"
    with pytest.raises(ValueError):
        inspect(c, None)
