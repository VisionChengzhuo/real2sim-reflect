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
ZH_MOTION = {
    ("x", 1): ("前移",),
    ("x", -1): ("后移",),
    ("y", 1): ("左移",),
    ("y", -1): ("右移",),
    ("z", 1): ("抬升",),
    ("z", -1): ("下放",),
    ("roll", 1): ("正向滚转",),
    ("roll", -1): ("负向滚转",),
    ("pitch", 1): ("正向俯仰",),
    ("pitch", -1): ("负向俯仰",),
    ("yaw", 1): ("正向偏航",),
    ("yaw", -1): ("负向偏航",),
    ("width", 1): ("张开夹爪",),
    ("width", -1): ("闭合夹爪",),
}
_TRANSLATION_DEADZONE = 0.5
_ROTATION_DEADZONE = 0.15


def _actual_axes(action, *, include_rotation=False):
    motion = {k: action["arm"][k] for k in ("x", "y", "z")}
    motion["width"] = action["gripper"]["width"]
    actual = {(k, 1 if v > 0 else -1) for k, v in motion.items() if abs(v) > _TRANSLATION_DEADZONE}
    if include_rotation:
        for k in ("roll", "pitch", "yaw"):
            v = action["arm"][k]
            if abs(v) > _ROTATION_DEADZONE:
                actual.add((k, 1 if v > 0 else -1))
    return actual


def directions(text, action):
    """Require both coverage and precision outside translation (0.5) and rotation (0.15) dead zones.

    Supports both English reflections and Chinese '。立即...。' corrective clauses.
    """
    _, sep, zh_clause = text.partition("。立即")
    if sep and zh_clause.endswith("。"):
        terms = set(zh_clause[:-1].split("、"))
        stated = {axis for axis, labels in ZH_MOTION.items() if terms.intersection(labels)}
        return bool(stated) and stated == _actual_axes(action, include_rotation=True)
    zh_stated = {axis for axis, labels in ZH_MOTION.items() if any(label in text for label in labels)}
    if zh_stated:
        return zh_stated == _actual_axes(action, include_rotation=True)
    words = set(re.findall(r"(?<![a-z-])(?:re-open|[a-z]+)(?![a-z-])", text.lower()))
    stated = {axis for axis, terms in MOTION.items() if words.intersection(terms)}
    return bool(stated) and stated == _actual_axes(action, include_rotation=False)


def assess_critical_states(
    suffix,
    *,
    perturbed=False,
    terminal_success=True,
    active_release=None,
    collateral_disturbed=None,
):
    """Dual-column audit comparing legacy reflection-count gating vs. §6.4 critical-state gating.

    Separately reports terminal success, active gripper release, and collateral disturbance
    instead of collapsing them into a single boolean.
    """
    check(bool(suffix), "empty suffix")
    n = len(suffix)
    nonempty = [i for i, step in enumerate(suffix) if step.get("reflection")]
    aligned = sum(int(directions(suffix[i]["reflection"], suffix[i]["action"])) for i in nonempty)
    step0_targeted = 0 in nonempty and directions(suffix[0]["reflection"], suffix[0]["action"])
    lower, upper = (3, 6) if perturbed else (1, 3)
    legacy_count_ok = lower <= len(nonempty) <= upper
    legacy_density_ok = 15 * n <= 100 * len(nonempty) <= 30 * n
    s64_ok = bool(nonempty) and step0_targeted and aligned == len(nonempty) and len(nonempty) <= upper
    return {
        "turns": n,
        "perturbed": bool(perturbed),
        "reflection_indices": nonempty,
        "reflection_count": len(nonempty),
        "aligned_count": aligned,
        "col_a_legacy_count_pass": legacy_count_ok,
        "col_a_legacy_density_pass": legacy_density_ok,
        "col_b_s64_critical_state_pass": s64_ok,
        "rescued_by_s64": s64_ok and not legacy_count_ok,
        "terminal_success": bool(terminal_success),
        "active_gripper_release": active_release,
        "collateral_disturbed": collateral_disturbed,
    }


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
