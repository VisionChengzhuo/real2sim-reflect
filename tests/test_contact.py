import pytest

from real2sim_reflect.contact import contact_settings, placement, terminal_reason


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
