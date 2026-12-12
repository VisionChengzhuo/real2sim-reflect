"""Causal takeover histories and physical replay evidence."""

import copy
import hashlib

import pytest

from real2sim_reflect.io import encoded
from real2sim_reflect.prefix import boundary, compare_observation, proposal, transition
from real2sim_reflect.protocol import ARM, PROMPT, packet


def pose(x):
    return {"arm": {a: float(x if a == "x" else 0) for a in ARM}, "gripper": {"width": 0.0}}


def attempt(values):
    return dict(
        instruction="Place the red bowl on the plate.",
        prefix=[],
        episode={"success": False},
        steps=[
            dict(
                state=pose(x),
                action=pose(2),
                images=[f"{i}-front", f"{i}-wrist"],
                reflection="",
                outcome="reached",
                valid=True,
                overflow=False,
                generated=9,
            )
            for i, x in enumerate(values)
        ],
    )


def test_takeover_is_causal_and_never_a_target():
    trace = attempt([0, 2, 4, 6, 8, 8, 10, 12, 14, 16, 18, 20])
    q = proposal(trace)
    assert q["cut"] == 5 and q["anomaly"] == "stalled/blocked" and q["history"] == 4
    assert q["observations"] == 10
    steps = trace["steps"]
    prompt = packet(trace["instruction"], steps[1:5], steps[5], takeover=True)
    assert prompt["images"] == [img for s in steps[1:6] for img in s["images"]]
    assert [m["role"] for m in prompt["messages"]] == ["system", "user"]
    assert prompt["messages"][0]["content"] == PROMPT
    content = prompt["messages"][1]["content"]
    assert all(content.count(w) == 4 for w in ("state(", "action(", "outcome("))
    assert q["packet_sha"] == hashlib.sha256(encoded(prompt).encode()).hexdigest()
    # The student has not yet acted at this point.
    steps[5]["action"] = pose(-9)
    steps[6]["state"] = pose(-1)
    assert proposal(trace) == q
    steps[4]["action"] = pose(3)
    assert proposal(trace)["packet_sha"] != q["packet_sha"]


def test_boundary_uses_only_observed_anomalies():
    assert boundary(attempt([0, 2, 0, 2])["steps"]) == (2, "backtrack")
    assert boundary(attempt([0, 2, 4, 6])["steps"]) is None
    assert boundary(attempt([0, 2, 4, 4])["steps"]) is None
    assert boundary(attempt([0, 2])["steps"]) is None
    trace = attempt([0, 2, 4, 6])
    trace["steps"][1]["outcome"] = "stopped"
    assert proposal(trace)["history"] == 2 and proposal(trace)["observations"] == 6
    trace["steps"][1]["outcome"] = "done"
    assert proposal(trace) is None


@pytest.mark.parametrize("flag,value", [("valid", False), ("overflow", True), ("generated", 0)])
def test_unusable_traces_excluded(flag, value):
    trace = attempt([0, 2, 0, 2])
    trace["steps"][3][flag] = value
    assert proposal(trace) is None
    trace["episode"]["success"] = True
    with pytest.raises(ValueError, match="clean student failure"):
        proposal(trace)
    trace["episode"]["success"] = False
    trace["prefix"] = [trace["steps"][0]]
    with pytest.raises(ValueError, match="clean student failure"):
        proposal(trace)


def test_physical_ledger_is_exact():
    controls = [[float(x) for x in range(7)]]
    step = dict(native_steps=1, raw_outcome="timeout", outcome="stopped")
    result = dict(executed=1, actions=copy.deepcopy(controls), outcome="timeout", rewards=[0.0])
    transition(result, step, controls, 0)
    for field, bad in [
        ("executed", 2),
        ("actions", [[0.0] * 7]),
        ("outcome", "reached"),
        ("rewards", [1.0]),
    ]:
        with pytest.raises(ValueError):
            transition(dict(result, **{field: bad}), step, controls, 0)


def test_camera_identity_and_state():
    class Image:
        mode = "RGB"
        size = (512, 512)

        def __init__(self, data):
            self.data = data

        def save(self, fp, format, **kwargs):
            assert format == "WEBP" and kwargs == {"lossless": True, "method": 1}
            fp.write(self.data)

    views = [b"front", b"wrist"]
    step = dict(state=pose(2), frame_hashes=[hashlib.sha256(v).hexdigest() for v in views])
    obs = dict(instruction="Move the bowl.", done=False, images=[Image(v) for v in views], state=pose(2))
    compare_observation(obs, step, obs["instruction"])
    for field, bad in [
        ("state", pose(2.01)),
        ("instruction", "Move the plate."),
        ("done", True),
        ("images", obs["images"][::-1]),
        ("images", obs["images"][:1]),
    ]:
        with pytest.raises(ValueError):
            compare_observation(dict(obs, **{field: bad}), step, obs["instruction"])
