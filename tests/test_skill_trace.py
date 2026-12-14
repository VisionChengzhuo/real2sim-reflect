"""Public examples exercise the retry logic without any replay assets."""

from collections import Counter
from pathlib import Path

import pytest

from real2sim_reflect.io import read
from real2sim_reflect.skill_trace import trace

DATA = Path(__file__).resolve().parents[1] / "examples/trajectories/sft2/recovery"


def sample(name):
    return read(DATA / f"{name}.json")


def test_gallery():
    counts = Counter()
    for path in sorted(DATA.glob("*.json")):
        record = read(path)
        assert record["sample"] == path.stem
        report = trace(record)
        assert "review only" in report
        counts[record["successful_stage"]] += 1
    assert counts == {"tier0": 2, "hint": 2, "skill": 4, "takeover": 9, None: 3}


def test_skill_restarts_without_changing_student_labels():
    record = sample("skill-regrasp")
    c = record["compression"]
    assert c["failed_end_state"] != record["steps"][0]["state"]
    assert record["steps"][0]["state"] == record["attempts"][1]["first_decision"]["state"]
    report = trace(record)
    assert report.index(record["hint_user_suffix"]) < report.index("Hint failed state")
    assert report.index("distill ok") < report.index(c["student_user_suffix"]) < report.index("skill  ")
    assert "review shortened field [场景/对象] 黑..." in report
    assert not any(t["reflection"] for t in record["steps"])
    assert record["offline_review"]["reflection"] in report


def test_same_actions_after_frozen_review():
    a, b = sample("missing-retreat"), sample("repair-cabinet")
    assert a["anchor_history"] == b["anchor_history"]
    assert a["quality_review"] == "rejected" and b["quality_review"] == "held"
    (edit,) = b["edits"]
    assert edit["step"] == 2 and not a["steps"][2]["reflection"]
    a["steps"][2]["reflection"] = edit["revised"]
    assert a["steps"] == b["steps"]


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["attempts"].pop(1),
        lambda r: r["attempts"][1].update(executed=0),
        lambda r: r["attempts"][1].update(result="terminal"),
        lambda r: r["attempts"][0].update(result="transport_error"),
        lambda r: r["attempts"][1]["first_decision"]["state"]["arm"].update(z=0.1),
        lambda r: r["compression"].update(derived_from="tier0"),
        lambda r: r["compression"]["last_executed"].pop(),
        lambda r: r["compression"]["last_executed"][-1].update(outcome="done"),
        lambda r: r["compression"].update(validation=["ok", "ok"]),
        lambda r: r["compression"].update(injected_on_decisions=1),
        lambda r: r["compression"].update(failed_views_matched=1),
        lambda r: r["compression"].update(verified_memory_tokens=61),
        lambda r: r["compression"]["before_budget"].update(strategy="改写为另一个动作"),
        lambda r: r["compression"]["before_budget"].update(object="<image>"),
        lambda r: r["steps"][0].update(reflection="前移3厘米"),
        lambda r: r["steps"][-1].update(outcome="stopped"),
        lambda r: r.update(training_published=True),
    ],
)
def test_reject_inconsistent_trace(change):
    record = sample("skill-regrasp")
    change(record)
    with pytest.raises(ValueError):
        trace(record)


def test_invalid_is_not_a_failed_rollout():
    record = sample("invalid-truncated")
    assert "student_skill_invalid" in trace(record)
    assert len(record["attempts"]) == 2
    record["compression"]["injected_on_decisions"] = 1
    with pytest.raises(ValueError):
        trace(record)


def test_rebuild_catches_unsubstantiated_shortening():
    class Count:
        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return [0] * 47

    record = sample("missing-retreat")
    assert "takeover" in trace(record, Count())
    c = record["compression"]
    c["student_user_suffix"] = c["student_user_suffix"].replace("黑色碗", "黑...", 1)
    with pytest.raises(ValueError, match="rebuilt"):
        trace(record, Count())
