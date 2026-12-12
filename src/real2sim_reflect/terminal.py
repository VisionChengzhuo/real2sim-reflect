"""Conservative end-state checks for successful trajectories."""

import math


def open_and_clear(motor, width, contacts):
    # The command changes in 0.25 increments. Integration can leave a tiny positive
    # residual at the zero crossing, which is insufficient evidence of opening.
    return math.isfinite(motor) and math.isfinite(width) and motor > 1e-6 and width > 1e-6 and contacts == 0


def released(row):
    return (
        open_and_clear(row["terminal_motor"], row["terminal_width"], row["finger_contacts"])
        and row["command_ends_closed"] is False
        and not row.get("no_release_terminal", False)
    )
