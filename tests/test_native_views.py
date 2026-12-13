from copy import deepcopy

import numpy as np
import pytest

from real2sim_reflect.native_views import reset_images, verify_refresh


def test_pears_stabilized_observation_and_camera_order():
    cameras = ("agentview", "wrist")
    keys = dict(agentview="front", wrist="hand")
    data = {
        "front": np.arange(27, dtype=np.uint8).reshape(3, 3, 3),
        "hand": np.full((3, 3, 3), 120, dtype=np.uint8),
    }
    front, wrist = reset_images(data, cameras, keys, 3)
    assert front.getpixel((0, 0)) == (24, 25, 26) and front.getpixel((2, 2)) == (0, 1, 2)
    data["hand"][:] = 0
    assert wrist.getpixel((2, 1)) == (120, 120, 120)
    with pytest.raises(ValueError):
        reset_images(data, cameras[::-1], keys, 3)
    with pytest.raises(ValueError):
        reset_images(data, cameras, keys, 4)
    data["hand"] = data["hand"].astype(np.float64)
    with pytest.raises(ValueError):
        reset_images(data, cameras, keys, 3)


def transcript():
    steps = [
        dict(images=["left", "right"], frame_hashes=["old", "old2"], state="s", reflection="", action=i)
        for i in range(3)
    ]
    first = dict(steps=steps, success=True, instruction="place", commands=[1, 2, 3])
    second = deepcopy(first)
    second["steps"][0]["frame_hashes"] = ["A", "B"]
    for i, step in enumerate(second["steps"]):
        step["images"] = [str(i), str(i + 1)]
    return first, second


def test_only_reset_images_may_change():
    first, second = transcript()
    verify_refresh(first, second, ["A", "B"])


@pytest.mark.parametrize(
    "fault", ["later", "wrong", "role", "state", "action", "failed", "length", "source", "native", "image"]
)
def test_reject_refresh_drift(fault):
    first, second = transcript()
    steps = second["steps"]
    if fault == "later":
        steps[1]["frame_hashes"].reverse()
    if fault == "wrong":
        steps[0]["frame_hashes"].reverse()
    if fault == "role":
        first["steps"][0]["reflection"] = steps[0]["reflection"] = "extra"
    if fault == "state":
        steps[1]["state"] = "changed"
    if fault == "action":
        steps[2]["action"] = 12
    if fault == "failed":
        second["success"] = False
    if fault == "length":
        steps.pop()
    if fault == "source":
        second["instruction"] = "other"
    if fault == "native":
        second["commands"].pop()
    if fault == "image":
        steps[1]["images"].pop()
    with pytest.raises(ValueError):
        verify_refresh(first, second, ["A", "B"])
