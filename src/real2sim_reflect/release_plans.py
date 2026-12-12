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
