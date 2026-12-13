"""Use the final PEAR stabilization observation for native demonstrations."""

import numpy as np
from PIL import Image

from .io import check


def reset_images(observation, cameras, keys, size):
    """Read the two original camera buffers without advancing the scene or re-rendering."""
    check(tuple(cameras) == ("agentview", "wrist"), "unexpected PEAR camera order")
    images = []
    for camera in cameras:
        frame = np.asarray(observation[keys[camera]])
        check(frame.shape == (size, size, 3) and frame.dtype == np.uint8, "invalid reset buffer")
        images.append(Image.fromarray(frame[::-1, ::-1].copy()))
    return images


def verify_refresh(original, updated, expected):
    """A view-only refresh may change the storage paths and the two initial camera buffers."""
    check(len(expected) == 2 and original["steps"], "missing reference views")
    check(original["success"] is True and updated["success"] is True, "unsuccessful replay")
    check(
        {k: v for k, v in original.items() if k != "steps"}
        == {k: v for k, v in updated.items() if k != "steps"},
        "episode changed",
    )
    for i, (before, after) in enumerate(zip(original["steps"], updated["steps"], strict=True)):
        check(
            len(before["images"])
            == len(after["images"])
            == len(before["frame_hashes"])
            == len(after["frame_hashes"])
            == 2,
            "missing camera",
        )
        for step in (before, after):
            check(step["reflection"] == "", "unexpected reflection")
        check(
            {k: v for k, v in before.items() if k not in ("images", "frame_hashes")}
            == {k: v for k, v in after.items() if k not in ("images", "frame_hashes")},
            "transition changed",
        )
        check(after["frame_hashes"] == (expected if i == 0 else before["frame_hashes"]), "camera mismatch")
