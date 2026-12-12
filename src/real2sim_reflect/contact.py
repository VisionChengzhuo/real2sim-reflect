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
