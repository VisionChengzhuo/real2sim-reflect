import base64
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from real2sim_reflect import flywheel
from real2sim_reflect.inference import request_bytes
from real2sim_reflect.protocol import ARM, canonical, parse

ACTION = {"arm": dict.fromkeys(ARM, 0.0), "gripper": {"width": 1.0}}
REFLECTION = "夹爪已闭合但未夹住物体。立即张开夹爪。"


@pytest.fixture
def parts(tmp_path):
    observation = [{"type": "text", "text": json.dumps({**ACTION, "private_marker": "omit me"})}]
    for camera in flywheel.CAMERAS:
        path = tmp_path / f"{camera}.png"
        Image.new("RGB", (512, 512)).save(path)
        observation.extend([{"type": "text", "text": f"[{camera}]"}, {"type": "image", "path": str(path)}])
    return observation


def test_recovery_adapters_use_two_views_and_shared_request_bytes(parts):
    turn = {"observation": parts, "action": ACTION, "outcome": "stopped"}
    packet, payload = flywheel.action_request("Put the mug away.", [turn] * 4, parts, first=True)
    assert payload == json.loads(request_bytes(packet, flywheel.MODEL))
    assert len(packet["images"]) == 10
    live = flywheel.guidance_request("Put the mug away.", parts, "Describe a qualitative correction.")
    encoded = [
        item["image_url"]["url"] for item in live["messages"][-1]["content"] if item["type"] == "image_url"
    ]
    assert len(encoded) == 2
    assert base64.b64decode(encoded[0].split(",")[1]).startswith(b"\x89PNG")
    assert "private_marker" not in json.dumps(live)


def test_live_integer_literals_keep_evaluation_strict(monkeypatch):
    import sys

    validator = SimpleNamespace(check_action=lambda action, schema: None)
    monkeypatch.setitem(
        sys.modules, "pear.agent_loop.protocol", SimpleNamespace(JsonBlockProtocol=validator)
    )
    raw = canonical(ACTION).replace('"x":0.0', '"x":0')
    with pytest.raises(ValueError, match="one decimal"):
        parse(raw)
    assert flywheel.decode({"content": raw}, "stop", {}) == (ACTION, "")
    with pytest.raises(ValueError, match="finished"):
        flywheel.decode({"content": raw, "reasoning": "extra"}, "stop", {})


def test_no_action_is_excluded_and_invalid_skill_stops_escalation():
    calls = []

    def restore():
        calls.append("restore")

    def attempt(tier, *, hint, memory):
        calls.append(tier)
        return {"status": "student_protocol_failure", "success": False}, []

    def unexpected(*args):
        pytest.fail("an excluded episode must not escalate")

    status, evidence = flywheel.recovery_funnel(
        restore, attempt, unexpected, unexpected, retry_statuses=set()
    )
    assert status == "excluded_no_native_actions"
    assert list(evidence) == ["tier0"]
    assert calls == ["restore", "tier0"]

    def unsuccessful(tier, *, hint, memory):
        calls.append(tier)
        return {"status": "turn_limit", "success": False}, ["executed action"]

    def invalid_skill(_turns):
        raise ValueError("malformed")

    status, evidence = flywheel.recovery_funnel(
        restore, unsuccessful, lambda: "hint", invalid_skill, retry_statuses={"turn_limit"}
    )
    assert status == "student_skill_invalid"
    assert list(evidence) == ["tier0", "hint"]


def test_training_rows_are_replay_bounded_and_prefix_is_unsupervised(parts):
    turn = {"observation": parts, "action": ACTION, "outcome": "stopped"}
    final = {"status": "terminal", "success": True}
    proof = {
        "terminal_success": True,
        "verified_success_turns": 1,
        "notes": {0: {"reflection": REFLECTION, "action": ACTION}},
    }
    rows = flywheel.training_rows(
        "Put the mug away.", [turn] * 4, [{**turn, "reflection": REFLECTION}, turn], final, proof
    )
    (row,) = rows
    assert len(row["images"]) == 10
    assert [item["role"] for item in row["messages"]] == ["system", "user", "assistant"]
    assert row["messages"][-1]["content"] == canonical(ACTION, REFLECTION)
    assert "private_marker" not in json.dumps(rows)
    with pytest.raises(ValueError, match="terminal"):
        flywheel.training_rows("Put the mug away.", [turn] * 4, [turn], {**final, "success": False}, proof)
