import pytest

from real2sim_reflect.contact import (
    contact_settings,
    phase_events,
    phase_placements,
    phase_settings,
    placement,
    terminal_reason,
)


def test_push_search_changes_geometry_without_gripper_events():
    a = contact_settings([-1.0, -1.0, 0.0])
    assert a == contact_settings(())
    effective = {(x[3], x[4], placement(0, False, x[5:])) for x in a}
    assert len(effective) == len(a) == 48
    assert all(not x[-1] and x[4] <= 14 for x in a)


def test_closed_fingers_never_move_the_placement_target():
    settings = contact_settings([-1.0, 1.0, -1.0])
    for x in settings:
        assert placement(-1, False, x[5:]) == (tuple(x[5:8]), False)
        assert placement(0, True, x[5:]) == ((0, 0, 0), False)
        assert placement(1, True, x[5:]) == ((0, 0, 0), x[8])
    with pytest.raises(ValueError):
        placement(0, False, [0, 0, 0, "yes"])


def test_open_contact_is_never_a_release():
    def step(d):
        return dict(action=dict(gripper=dict(width=d)))

    touch = dict(no_release_terminal=True, terminal_width=7.9, terminal_motor=1.0, finger_contacts=1)
    assert terminal_reason([step(0)], touch) == "open_contact"
    for changes in (dict(terminal_width=1), dict(terminal_motor=1e-16), dict(finger_contacts=0)):
        assert terminal_reason([step(0)], dict(touch, **changes)) == "uncertain_release"
    assert terminal_reason([step(-1), step(1)], touch) == "uncertain_release"
    clear = dict(touch, no_release_terminal=False, finger_contacts=0)
    assert terminal_reason([step(-1)], clear) == "uncertain_release"
    assert terminal_reason([step(-1), step(1)], clear) == "candidate"


def test_new_approach_offsets_respect_release_and_retreat():
    anchors = [(1, 0), (3, -1), (6, 0), (9, 1), (12, 0), (14, -1), (15, 1), (17, 0)]
    a = (0.5, 0.0, 0.0)
    b = (0.0, 0.0, -0.5)
    off = (0, 0, 0)
    assert list(phase_placements(anchors, a, b)) == [
        (a, False),
        (a, False),
        (off, False),
        (off, True),
        (b, False),
        (b, False),
        (off, True),
        (off, False),
    ]
    with pytest.raises(ValueError, match="grasp order"):
        list(phase_placements([(1, -1), (2, -1)], a, b))


def test_phase_search_is_finite_and_reproducible():
    settings = phase_settings()
    assert settings == phase_settings()
    assert len(settings) == len(set(settings)) == 48
    assert len({(s[0], s[2], s[5]) for s in settings}) == 48
    assert all(s[4] == 14 and s[-1] > 0 for s in settings)
    assert any(s[5] != s[6] for s in settings)


def test_release_cannot_pass_pinch_or_following_approach():
    signals = [-1, 1, 1, 1, 0, -1, -1, 1, 1, -1]
    heights = [10, 6, 5, 4, 1, 0, 6, 7, 4, 1, 0]
    assert phase_events(signals, heights, 10, 8) == {4: -1, 5: 1, 8: -1, 9: 1}
    assert phase_events(signals, heights, 0, 2) == {1: -1, 3: 1, 7: -1, 8: 1}
    assert phase_events([-1, 1, 1, 1], [9, 5, 4, 3, 2], 8, 2) == {4: -1}
    assert phase_events([1, -1], [1, 1, 1], 8, 2) is None
    assert phase_events([-1, 0, -1], [1, 1, 1, 1], 8, 2) == {}
    with pytest.raises(ValueError, match="non-finite"):
        phase_events([float("nan")], [1, 2], 1, 1)
    with pytest.raises(ValueError, match="timing"):
        phase_events([1], [1], 1, 1)
