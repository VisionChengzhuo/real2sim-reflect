"""An opt-in sequential adapter for PEAR's reset-and-replay environments."""

from contextlib import contextmanager
from copy import copy

from .io import check


class Sequential:
    """Reuse one live scene for a strictly linear episode, preserving PEAR's controller."""

    def __init__(self, *args, **kwargs):
        self._running = False
        self._finished = False
        self._commands = None
        super().__init__(*args, **kwargs)

    def _open_scene(self):
        if self._commands is None:
            return super()._open_scene()
        check(self.scene is not None, "lost sequential scene")
        return self.scene.env._get_observations(force_update=False)

    @contextmanager
    def _no_render(self):
        with super()._no_render():
            yield
        if self._commands is not None:
            # PEAR takes one forced camera observation after the native controller.
            # robosuite updates the sampling clocks even for a forced observation.
            # Render from disposable copies, retaining the original physics clocks.
            env = self.scene.env
            check(self._render_state is None, "unexpected nested camera update")
            self._render_state = env, env._observables, env._obs_cache
            env._observables = type(env._observables)(
                (key, copy(sensor)) for key, sensor in env._observables.items()
            )
            env._obs_cache = env._obs_cache.copy()

    def _close_scene(self):
        if not self._running:
            self._finished = True
            super()._close_scene()

    def rollout(self, history, action):
        check(not self._finished and not self._running, "episode already closed or busy")
        self._render_state = None
        limits = self.MAX_STEP_N_BY_SUITE
        try:
            expected = self._commands
            check((expected is None) == (action is None), "invalid initial observation")
            check(history == (expected or []), "cannot branch a sequential scene")
            remaining = limits[self.suite] - len(history)
            check(remaining > 0, "physics budget exhausted")
            self.MAX_STEP_N_BY_SUITE = {**limits, self.suite: remaining}
            self._running = True
            # PEAR still selects every native action, reward, image and stop reason.
            result = super().rollout([], action)
            check(len(result["actions"]) == result["executed"] <= remaining, "invalid controller length")
            self._commands = (expected or []) + [list(v) for v in result["actions"]]
            self._finished = result["done"]
            return result
        except BaseException:
            self._finished = True
            raise
        finally:
            if self._render_state is not None:
                owner, sensors, cache = self._render_state
                owner._observables, owner._obs_cache = sensors, cache
                self._render_state = None
            self._running = False
            self.MAX_STEP_N_BY_SUITE = limits
            if self._finished:
                self._close_scene()


class SequentialPlus(Sequential):
    """Pass the absolute native step to PEAR's deterministic per-frame noise function."""

    def _frame(self, observation, camera, step):
        # rollout sees an empty prefix, so PEAR's step is relative to the current chunk.
        return super()._frame(observation, camera, len(self._commands or ()) + step)
