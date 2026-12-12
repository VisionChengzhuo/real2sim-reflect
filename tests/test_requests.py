import hashlib
import json

import pytest
from PIL import Image

from real2sim_reflect.inference import frame_encoder, request_bytes
from real2sim_reflect.io import digest
from real2sim_reflect.protocol import ARM, packet
from real2sim_reflect.request_checks import verify_payloads


def trial(root):
    pose = dict(arm={k: 0.0 for k in ARM}, gripper={"width": 6.0})
    steps = []
    for i in range(3):
        images = []
        for view, name in enumerate(["agentview", "wrist"]):
            fname = root / f"{i:02d}-{name}.webp"
            Image.new("RGB", (512, 512), (i * 20, view * 60, 13)).save(fname, lossless=True)
            images.append(str(fname))
        step = dict(
            state=pose,
            action=pose,
            outcome="reached",
            reflection="",
            images=images,
            frame_hashes=list(map(digest, images)),
        )
        prompt = packet("Place the bowl.", steps, step)
        raw = request_bytes(prompt, "student")
        data = json.loads(raw)
        assert data["model"] == "student" and data["seed"] == 0 and data["temperature"] == 0
        assert not data["stream"] and data["chat_template_kwargs"] == {"enable_thinking": False}
        step.update(messages=prompt["messages"], body_sha=hashlib.sha256(raw).hexdigest())
        steps.append(step)
    return dict(steps=steps, prefix=[], instruction="Place the bowl.")


def test_payload_check_binds_visual_history_model_and_text(tmp_path):
    trace = trial(tmp_path)
    assert verify_payloads(tmp_path, trace, "student")["requests"] == 3
    with pytest.raises(ValueError, match="payload drift"):
        verify_payloads(tmp_path, trace, "other")
    trace["steps"][0]["outcome"] = "stopped"
    with pytest.raises(ValueError, match="projection"):
        verify_payloads(tmp_path, trace, "student")


def test_replacing_frame_and_its_digest_does_not_change_sealed_request(tmp_path):
    trace = trial(tmp_path)
    step = trace["steps"][1]
    f = tmp_path / "01-agentview.webp"
    Image.new("RGB", (512, 512), (54, 0, 80)).save(f, lossless=True)
    step["frame_hashes"][0] = digest(f)
    with pytest.raises(ValueError, match="payload drift"):
        verify_payloads(tmp_path, trace, "student")


def test_image_cache_is_bounded_and_sees_content_changes(tmp_path):
    steps = trial(tmp_path)["steps"]
    cache = frame_encoder()
    for i, step in enumerate(steps):
        msg = packet("Place the bowl.", steps[:i], step)
        baseline = request_bytes(msg, "student")
        assert request_bytes(msg, "student", encode_frame=cache) == baseline
    assert cache.cache_info().hits == 4
    assert cache.cache_info().misses == 6
    assert cache.cache_info().currsize == 2
    msg = packet("Place the bowl.", [], steps[-1])
    before = request_bytes(msg, "student", encode_frame=cache)
    Image.new("RGB", (512, 512), (1, 2, 3)).save(steps[-1]["images"][1], lossless=True)
    after = request_bytes(msg, "student", encode_frame=cache)
    assert after != before
    assert after == request_bytes(msg, "student")
    assert frame_encoder().cache_info().currsize == 0
