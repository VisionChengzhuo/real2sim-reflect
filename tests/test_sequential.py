from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from real2sim_reflect.sequential import Sequential


class FakeScene:
    def __init__(self):
        self.env = self
        self._observables = {"view": SimpleNamespace(clock=0)}
        self._obs_cache = {}

    def _get_observations(self, force_update=False):
        sensor = self._observables["view"]
        if force_update:
            sensor.clock += 1
            self._obs_cache["view"] = sensor.clock
        return sensor.clock


class FakePear:
    MAX_STEP_N_BY_SUITE = {"test": 3}
    suite = "test"

    def __init__(self):
        self.scene = None
        self.open_count = 0
        self.close_count = 0

    def _open_scene(self):
        self._close_scene()
        self.scene = FakeScene()
        self.open_count += 1
        return 0

    def _close_scene(self):
        if self.scene is not None:
            self.close_count += 1
            self.scene = None

    def _no_render(self):
        return nullcontext()

    def rollout(self, history, action):
        assert not history
        try:
            before = self._open_scene()
            size = 0
            if action is not None:
                size = min(action, self.MAX_STEP_N_BY_SUITE[self.suite])
                with self._no_render():
                    self.scene._observables["view"].clock += size
                self.scene._get_observations(force_update=True)
                if action == -1:
                    raise IndexError("failed sensor")
            return dict(
                start=before,
                actions=[[n] for n in range(size)],
                executed=size,
                done=size == self.MAX_STEP_N_BY_SUITE[self.suite],
            )
        finally:
            self._close_scene()


class Resident(Sequential, FakePear):
    pass


def test_single_reset_native_budget_and_isolated_render_clock():
    env = Resident()
    env.rollout([], None)
    original = env.scene._observables["view"]
    a = env.rollout([], 2)
    assert a["start"] == 0 and not a["done"]
    assert env.scene._observables["view"] is original
    assert original.clock == 2 and not env.scene._obs_cache
    assert env.open_count == 1 and env.close_count == 0
    b = env.rollout(a["actions"], 2)
    assert b["start"] == 2 and b["done"] and b["executed"] == 1
    assert env.MAX_STEP_N_BY_SUITE == {"test": 3}
    assert env.open_count == env.close_count == 1
    with pytest.raises(ValueError, match="closed"):
        env.rollout([], None)


@pytest.mark.parametrize("change", ["branch", "reset", "exception"])
def test_refuse_branch_and_close_on_error(change):
    env = Resident()
    env.rollout([], None)
    a = env.rollout([], 1)
    actions = a["actions"]
    if change == "branch":
        actions[0][0] = 999
    with pytest.raises((ValueError, IndexError)):
        env.rollout(actions, {"branch": 1, "reset": None, "exception": -1}[change])
    assert env.close_count == 1 and env.scene is None and env.MAX_STEP_N_BY_SUITE == {"test": 3}


def test_plus_noise_uses_absolute_native_step():
    from real2sim_reflect.sequential import SequentialPlus

    class Plus(FakePear):
        def _frame(self, observation, camera, step):
            return observation, camera, step

    class ResidentPlus(SequentialPlus, Plus):
        pass

    env = ResidentPlus()
    assert env._frame("initial", "agentview", 0) == ("initial", "agentview", 0)
    env.rollout([], None)
    env.rollout([], 2)
    assert env._frame("next", "agentview", 1) == ("next", "agentview", 3)
    assert env._frame("next", "wrist", 1) == ("next", "wrist", 3)
    env._close_scene()
