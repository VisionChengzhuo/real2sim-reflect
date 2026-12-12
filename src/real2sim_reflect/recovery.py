"""Project an independently verified recovery into single-turn supervised rows.

Only the successful suffix is trainable. The prefix is image and text context.
"""

import re
from pathlib import Path

from .io import check, digest
from .protocol import PROMPT, canonical, packet, reflection, state

TRIGGERS = frozenset({"takeover/perturbed", "grasp_fail/slip", "stalled/blocked", "backtrack"})
MOTION = {
    ("x", 1): ("forward", "forwards"),
    ("x", -1): ("backward", "backwards"),
    ("y", 1): ("left",),
    ("y", -1): ("right",),
    ("z", 1): ("up", "lift", "raise"),
    ("z", -1): ("down", "lower", "descend"),
    ("width", 1): ("open", "re-open", "reopen"),
    ("width", -1): ("close", "squeeze"),
}


def directions(text, action):
    """Require both coverage and precision outside a half-centimeter translation dead zone."""
    words = set(re.findall(r"(?<![a-z-])(?:re-open|[a-z]+)(?![a-z-])", text.lower()))
    stated = {axis for axis, terms in MOTION.items() if words.intersection(terms)}
    motion = {k: action["arm"][k] for k in ("x", "y", "z")}
    motion["width"] = action["gripper"]["width"]
    actual = {(k, 1 if v > 0 else -1) for k, v in motion.items() if abs(v) > 0.5}
    return bool(stated) and stated == actual


def check_views(step):
    check(len(step["images"]) == len(step["frame_hashes"]) == 2, "missing camera pair")
    for image, target in zip(step["images"], step["frame_hashes"], strict=True):
        path = Path(image)
        check(path.is_file() and not path.is_symlink() and digest(path) == target, "unverified camera view")


def project(instruction, preceding, suffix, *, success, released, count_tokens):
    """Build rows after an authenticated physical replay, omitting privileged evidence by construction."""
    check(success is True and released is True, "requires successful released terminal state")
    check(len(preceding) >= 2 and suffix and suffix[-1]["outcome"] == "done", "missing recovery")
    prefix = preceding[-4:]
    for step in prefix:
        check(step["outcome"] in ("reached", "stopped"), "invalid prefix terminal")
        state(step["state"])
        canonical(step["action"])
        check_views(step)
    active = aligned = 0
    rows = []
    for i, step in enumerate(suffix):
        check_views(step)
        check(step["native_steps"] > 0, "no executed command")
        if i != len(suffix) - 1:
            check(step["outcome"] in ("reached", "stopped"), "early terminal state")
        text = reflection(step["reflection"])
        anomaly = step.get("anomaly")
        check((anomaly in TRIGGERS) if text else not anomaly, "reflection trigger mismatch")
        if text:
            check(40 <= count_tokens(text) <= 60, "reflection length")
            active += 1
            aligned += int(directions(text, step["action"]))
        row = packet(instruction, prefix + suffix[:i], step, takeover=i == 0)
        check(row["messages"][0] == {"role": "system", "content": PROMPT}, "prompt drift")
        row["messages"].append({"role": "assistant", "content": canonical(step["action"], text)})
        rows.append(row)
    for n in (len(preceding) + len(suffix), len(suffix)):
        check(15 * n <= 100 * active <= 30 * n, "reflection density")
    check(100 * aligned >= 98 * active, "incorrect or incomplete direction")
    expected = [p for step in prefix + suffix[:1] for p in step["images"]]
    check(rows[0]["images"] == expected, "history lost or reordered")
    return rows, dict(prefix=len(prefix), examples=len(rows), reflections=active, aligned=aligned)
