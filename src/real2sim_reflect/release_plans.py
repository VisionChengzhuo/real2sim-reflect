"""Try a slightly earlier release without changing the demonstrated approach."""

from .io import encoded
from .protocol import ARM


def alternatives(steps):
    """Edit the last few decisions only. Each proposal still requires a full physical replay."""
    actions = [s["action"] for s in steps]
    seen = {encoded(actions)}
    n = len(actions)
    # For a downward place, open while hovering over the support. Keep the
    # object clear of a descending palm long enough for the fingers to separate.
    final = actions[-1]
    if final["gripper"]["width"] >= 0 and final["arm"]["z"] < -0.5:
        opening = max(0.1, round(8.0 - steps[-1]["state"]["gripper"]["width"], 1))
        for z in (0.0, 2.0, 4.5, -1.0):
            arm = dict(final["arm"], z=z)
            sequence = actions[:-1] + [dict(arm=arm, gripper=dict(width=opening))]
            txt = encoded(sequence)
            if txt not in seen:
                seen.add(txt)
                yield n - 1, sequence
        if actions[-2]["gripper"]["width"] == 0:
            for height in (3.0, 6.0, 9.0):
                previous = actions[-2]
                arm = dict(previous["arm"], z=round(previous["arm"]["z"] + height, 1))
                sequence = actions[:-2] + [
                    dict(arm=arm, gripper=dict(width=0.0)),
                    dict(arm=dict(final["arm"], z=0.0), gripper=dict(width=opening)),
                ]
                txt = encoded(sequence)
                if txt not in seen:
                    seen.add(txt)
                    yield n - 2, sequence
    # Delay contact with the receiving surface by lifting the approach a little.
    # Leave the original grasp and the release direction intact.
    if actions[-1]["gripper"]["width"] > 0 and actions[-2]["gripper"]["width"] == 0:
        for height in (0.5, 1.0, 1.8, 2.6, 3.4):
            before = actions[-2]
            motion = dict(before["arm"], z=round(before["arm"]["z"] + height, 1))
            sequence = actions[:-2] + [dict(arm=motion, gripper=dict(width=0.0)), actions[-1]]
            seen.add(encoded(sequence))
            yield n - 2, sequence
    for index in range(n - 1, max(n - 4, 2), -1):
        command = actions[index]
        # Do not edit the grasp that lifted the object.
        if command["gripper"]["width"] < 0:
            break
        opening = max(0.1, round(8.0 - steps[index]["state"]["gripper"]["width"], 1))
        for fraction, height in ((0.0, 0.0), (0.0, 0.8), (0.65, 0.0), (0.85, 0.0), (0.0, 1.5)):
            if fraction and n == 14:
                continue
            motion = command["arm"]
            lead = {k: round(motion[k] * fraction, 1) for k in ARM}
            rest = {k: round(motion[k] - lead[k] + (height if k == "z" else 0), 1) for k in ARM}
            sequence = actions[:index]
            if any(lead.values()):
                sequence.append(dict(arm=lead, gripper=dict(width=0.0)))
            sequence.append(dict(arm=rest, gripper=dict(width=opening)))
            sequence.extend(actions[index + 1 :])
            key = encoded(sequence)
            if key in seen:
                continue
            seen.add(key)
            yield index, sequence


def split_placement(steps):
    """Separate transport from opening, preserving the grasp and its measured prefix."""
    actions = [s["action"] for s in steps]
    n = len(actions)
    if not 6 <= n <= 14:
        return
    last_close = next((i for i in reversed(range(n)) if actions[i]["gripper"]["width"] < 0), None)
    if last_close is None or last_close == n - 1:
        return
    seen = {encoded(actions), *(encoded(seq) for _, seq in alternatives(steps))}
    # Try the original last move, then the last two moves together when a
    # descent may have made contact before the final command.
    for first in (n - 1, n - 2):
        if first < 3 or first <= last_close or first + 2 > 14:
            continue
        if any(a["gripper"]["width"] != 0 for a in actions[last_close + 1 : -1]):
            return
        width = steps[first]["state"]["gripper"]["width"]
        if not 0 <= width < 8:
            continue
        opening = max(0.1, round(8.0 - width, 1))
        delta = {key: round(sum(a["arm"][key] for a in actions[first:]), 1) for key in ARM}
        for raise_by in (2.0, 3.5, 5.0, 1.0, 6.5):
            for dx, dy in ((0.0, 0.0), (0.8, 0.0), (-0.8, 0.0), (0.0, 0.8), (0.0, -0.8)):
                carry = dict(
                    delta,
                    x=round(delta["x"] + dx, 1),
                    y=round(delta["y"] + dy, 1),
                    z=round(delta["z"] + raise_by, 1),
                )
                if not any(carry.values()):
                    continue
                sequence = actions[:first] + [
                    dict(arm=carry, gripper=dict(width=0.0)),
                    dict(arm=dict.fromkeys(ARM, 0.0), gripper=dict(width=opening)),
                ]
                signature = encoded(sequence)
                if signature in seen:
                    continue
                seen.add(signature)
                yield first, sequence


def withdraw(steps):
    """Try opening during a short upward retreat, after an unchanged grasp."""
    n = len(steps)
    if not 6 <= n <= 14:
        return
    actions = [s["action"] for s in steps]
    close = next((i for i in reversed(range(n)) if actions[i]["gripper"]["width"] < 0), None)
    if close is None or close == n - 1 or any(a["gripper"]["width"] != 0 for a in actions[close + 1 : -1]):
        return

    # Infer the carry target from the observed approach. An interrupted descent
    # may have moved only a fraction of the preceding command.
    destination = steps[-1]["state"]["arm"]
    final = actions[-1]["arm"]
    seen = set()
    for first in (n - 1, n - 2):
        if first < 3 or first <= close or not 6 <= first + 2 <= 14:
            continue
        state = steps[first]["state"]
        width = state["gripper"]["width"]
        if not 0 <= width < 8:
            continue
        delta = {
            axis: round(destination[axis] - state["arm"][axis] + final[axis], 1) for axis in ("x", "y", "z")
        }
        # Avoid mixing the tool's rotations with the straight retreat.
        if any(a["arm"][axis] for axis in ARM[3:] for a in actions[first:]):
            continue
        opening = max(0.1, round(8.0 - width, 1))
        for height in (4.0, 6.0, 8.0, 2.0, 10.0, 0.0):
            for retract, fraction in ((2.5, 1.0), (4.5, 1.0), (2.5, 0.9), (4.5, 0.8)):
                carry = dict.fromkeys(ARM, 0.0)
                carry.update(
                    x=round(fraction * delta["x"], 1),
                    y=round(fraction * delta["y"], 1),
                    z=round(delta["z"] + height, 1),
                )
                if not any(carry.values()):
                    continue
                retreat = dict.fromkeys(ARM, 0.0)
                retreat.update(
                    x=round(delta["x"] - carry["x"], 1),
                    y=round(delta["y"] - carry["y"], 1),
                    z=retract,
                )
                proposal = actions[:first] + [
                    dict(arm=carry, gripper=dict(width=0.0)),
                    dict(arm=retreat, gripper=dict(width=opening)),
                ]
                signature = encoded(proposal)
                if signature not in seen:
                    seen.add(signature)
                    yield first, proposal
