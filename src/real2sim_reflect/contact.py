"""Deterministic alternative approaches for contact-sensitive demonstration replay.

Keep the pose reference of every keyframe. Offset the pre-grasp approach to
compensate for discrete controller stops. Opening during descent can let the
fingers clear the object before the task ends.
"""

from .io import check

# Pre-grasp offsets in the robot base frame, in the controller's units.
OFFSETS = (
    (0.0, 0.0, -0.6),
    (0.6, 0.0, 0.0),
    (-0.6, 0.0, 0.0),
    (0.0, 0.0, 0.6),
    (0.0, -0.6, 0.0),
    (0.0, 0.6, 0.0),
    (0.6, 0.0, -0.6),
    (-0.6, 0.0, -0.6),
    (0.0, 0.0, -1.2),
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 0.0, 1.2),
    (0.0, -1.2, 0.0),
    (0.0, 1.2, 0.0),
    (0.6, 0.0, 0.6),
    (-0.6, 0.0, 0.6),
)


def placement(grip, closed_before, adjustments):
    dx, dy, dz, combine = adjustments
    check(grip in {-1, 0, 1} and type(combine) is bool, "invalid contact setting")
    return ((dx, dy, dz) if not closed_before else (0.0, 0.0, 0.0)), bool(grip > 0 and combine)


def contact_settings(signals):
    """Vary approach geometry even for pushes and hooks with no gripper events."""
    grasps = any(float(x) >= 0.5 for x in signals)
    settings = []
    for advance, lift, vertical, slots, combine in (
        (7, 2.4, 1.6, 14, True),
        (0, 1.5, 1.0, 12, False),
        (10, 3.0, 2.0, 13, True),
    ):
        for dx, dy, dz in OFFSETS:
            settings.append(
                (
                    advance if grasps else 0,
                    0.0,
                    lift if grasps else 0.0,
                    vertical,
                    slots,
                    dx,
                    dy,
                    dz,
                    combine and grasps,
                )
            )
    return tuple(settings)


def phase_settings():
    """Bound the search by preserving one paired offset per controller configuration."""
    zero = (0.0, 0.0, 0.0)
    settings = []
    for variant, (advance, early, lift, vertical) in enumerate(
        (
            (6, 4, 1.2, 1.6),
            (0, 8, 0.0, 1.0),
            (9, 1, 3.6, 2.0),
        )
    ):
        for i, first in enumerate(OFFSETS):
            later = (first, zero, OFFSETS[(i + 3) % len(OFFSETS)])[variant]
            settings.append((advance, 0.0, lift, vertical, 14, first, later, early))
    return tuple(settings)


def phase_events(signals, heights, advance, early):
    """Move a release earlier without changing the order of the gripper events."""
    import math

    check(len(heights) == len(signals) + 1 and advance >= 0 and early >= 0, "invalid phase timing")
    changes = []
    opened = True
    for i, signal in enumerate(signals):
        check(math.isfinite(signal), "non-finite grip")
        if abs(signal) < 0.5 or opened == (signal < 0):
            continue
        opened = not opened
        changes.append((i, 1 if opened else -1))
    events = {}
    previous = 0
    for j, (frame, grip) in enumerate(changes):
        if grip < 0:
            upper = changes[j + 1][0] - 1 if j + 1 < len(changes) else len(signals)
            first = max(frame, previous + 1)
            last = min(upper, frame + advance)
            if first > last:
                return None
            index = min(range(first, last + 1), key=lambda i: heights[i])
        else:
            index = max(previous + 1, frame - early)
            if index > frame:
                return None
        events[index] = grip
        previous = index
    return events


def phase_placements(anchors, first, later):
    """Apply offsets only on approach, resetting after each combined release."""
    approaching = True
    remaining = sum(grip < 0 for _, grip in anchors)
    bias = first
    for _, grip in anchors:
        check(grip in (-1, 0, 1), "invalid grip")
        check(not grip or (grip < 0) == approaching, "invalid grasp order")
        yield (bias if approaching and remaining else (0.0, 0.0, 0.0)), grip > 0
        if grip:
            remaining -= int(grip < 0)
            approaching = grip > 0
            bias = later


def terminal_reason(steps, evidence):
    """Keep open-finger pushes and hooks under a separate non-training receipt."""
    import math

    widths = [s["action"]["gripper"]["width"] for s in steps]
    last = next((w for w in reversed(widths) if w), 0)
    if last >= 0 and evidence["no_release_terminal"] is False:
        return "candidate"
    width, motor = evidence["terminal_width"], evidence["terminal_motor"]
    if (
        not any(widths)
        and evidence["no_release_terminal"] is True
        and math.isfinite(width)
        and width >= 6.0
        and math.isfinite(motor)
        and motor > 1e-6
        and evidence["finger_contacts"] > 0
    ):
        return "open_contact"
    return "uncertain_release"
