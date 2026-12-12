"""PEAR environments with pinned resets and an optional intervention at a native step."""

import hashlib
import re

import numpy as np
from pear.envs.libero.env import LiberoEnv, MotionController
from PIL import Image

from .io import check, digest


def vector_hash(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").tobytes()).hexdigest()


def save_views(images, root, index):
    check(len(images) == 2, "dual-view observation required")
    paths = []
    for label, image in zip(("agentview", "wrist"), images, strict=True):
        check(
            image.size == (512, 512) and image.mode == "RGB" and np.ptp(np.asarray(image)) > 0,
            "invalid frame",
        )
        p = root / f"{index:02d}-{label}.webp"
        image.save(p, lossless=True, method=1)
        paths.append(str(p.resolve()))
    return dict(images=paths, frame_hashes=list(map(digest, paths)))


def integration(scene):
    import mujoco

    model, data = scene.sim.model._model, scene.sim.data._data
    kind = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(model, kind))
    mujoco.mj_getState(model, data, values, kind)
    return vector_hash(values)


def apply_event(scene, row):
    """Replay one recorded perturbation only at the exact state it was made on."""
    event = row["event"]
    check(event["kind"] == row["kind"] and event["step"] == row["native"], "event or boundary changed")
    check(integration(scene) == row["before"], "pre-event state mismatch")
    joint = scene.sim.model._model.joint(event["joint"])
    data = scene.sim.data._data
    for dest, start, src in (
        (data.qpos, joint.qposadr[0], event["qpos"]),
        (data.qvel, joint.dofadr[0], event["qvel"]),
    ):
        check(0 < len(src) <= 7 and np.isfinite(src).all(), "invalid joint record")
        dest[start : start + len(src)] = src
    scene.sim.forward()
    obs = scene.env._get_observations(force_update=True)
    check(integration(scene) == row["after"] and not scene.check_success(), "post-event state mismatch")
    return obs


class Demonstration(LiberoEnv):
    """A PEAR solver initialized from the first recorded state of a demonstration."""

    def __init__(self, row, root):
        super().__init__(row["suite"], row["task_id"], 0)
        self.row = row
        self.root = root
        self.prefix = []
        self.mirror = LiberoEnv(self.suite, self.task_id, 0)
        self.executed = []
        import h5py

        with h5py.File(row["source"], "r") as f:
            self.initial = f[f"data/demo_{row['demo']}/states"][0]
        check(vector_hash(self.initial) == row["initial_sha"], "wrong demonstration")

    def _open_scene(self):
        self._close_scene()
        from libero.libero.envs.env_wrapper import ControlEnv

        self.scene = ControlEnv(
            use_camera_obs=False,
            has_offscreen_renderer=False,
            has_renderer=False,
            bddl_file_name=self._benchmark().get_task_bddl_file_path(self.task_id),
            camera_heights=512,
            camera_widths=512,
            hard_reset=False,
        )
        return self._reset_demo()

    def _reset_demo(self):
        scene = self.scene
        scene.seed(self.SEED)
        scene.reset()
        scene.sim.reset()
        scene.set_init_state(self.initial.copy())
        gripper = scene.robots[0].gripper
        for _ in range(220):
            gripper.format_action(np.array([-1.0]))
        obs = scene.env._get_observations(force_update=True)
        check(np.max(np.abs(scene.get_sim_state() - self.initial)) <= 1e-12, "demo reset drift")
        if "reset" in self.row:
            check(vector_hash(scene.get_sim_state()) == self.row["reset"], "wrong demo reset")
        check(not scene.check_success(), "initial state already solved")
        return obs

    def _views(self):
        mirror = self.mirror
        if mirror.scene is None:
            mirror.scene = mirror._scene_cls(
                bddl_file_name=self._benchmark().get_task_bddl_file_path(self.task_id),
                camera_heights=512,
                camera_widths=512,
                hard_reset=False,
            )
            mirror.scene.seed(self.SEED)
            with mirror._no_render():
                mirror.scene.reset()
        flat = self.scene.get_sim_state().copy()
        view = mirror.scene.set_init_state(flat.copy())
        check(
            np.max(np.abs(flat - mirror.scene.get_sim_state())) <= 1e-12
            and np.array_equal(flat, self.scene.get_sim_state()),
            "camera state drift",
        )
        return [
            Image.fromarray(
                np.ascontiguousarray(view[self.OBSERVATION_KEY_BY_CAMERA[k]][::-1, ::-1], dtype=np.uint8)
            )
            for k in self.CAMERAS
        ]

    def _close_scene(self):
        self.mirror._close_scene()
        super()._close_scene()

    def rollout(self, history, action):
        check(history == self.executed, "unexpected branch of the intervention")
        if action is None:
            check(not history, "rollout already started")
            self.obs = self._open_scene()
            actions, rewards, done, outcome = [], [], False, None
        else:
            remaining = self.MAX_STEP_N_BY_SUITE[self.suite] - len(history)
            self.obs, actions, rewards, done, outcome = MotionController(self.scene, self.obs, action).move(
                remaining
            )
            self.executed.extend(actions)
        check(bool(done and sum(rewards) > 0) == bool(self.scene.check_success()), "reward state mismatch")
        check(not self.scene.sim.data._data.warning.number.sum(), "simulation warning")
        instruction = re.sub(
            r"\b(left|right)\b",
            lambda m: self.MIRRORED_SIDE_BY_SIDE[m.group(1)],
            str(self._benchmark().get_task(self.task_id).language),
        )
        return dict(
            state=MotionController.state(self.scene, self.obs),
            instruction=instruction,
            actions=actions,
            rewards=rewards,
            executed=len(actions),
            done=done,
            outcome=outcome,
            images=None if done else self._views(),
        )


class Intervention(Demonstration):
    """Verify the recorded action prefix before applying the frozen intervention."""

    def _open_scene(self):
        obs = super()._open_scene()
        scene, row = self.scene, self.row
        check("reset" in row, "missing intervention reset")
        prefix = []
        for i, stored in enumerate(row["history"]):
            check(
                vector_hash(scene.get_sim_state()) == stored["pre_sha"]
                and MotionController.state(scene, obs) == stored["state"],
                "divergent prefix observation",
            )
            step = dict(stored)
            if not self.prefix and i >= len(row["history"]) - 2:
                dest = self.root / "prefix"
                dest.mkdir(exist_ok=True)
                step.update(save_views(self._views(), dest, i))
            obs, actions, _, done, status = MotionController(scene, obs, stored["action"]).move(520)
            check(
                not done
                and status == stored["outcome"]
                and len(actions) == stored["native_steps"]
                and vector_hash(actions) == stored["native_sha"]
                and vector_hash(scene.get_sim_state()) == stored["post_sha"],
                "divergent prefix action",
            )
            prefix.append(step)
        if not self.prefix:
            self.prefix = prefix[-6:]
        check(sum(step["native_steps"] for step in prefix) == row["native"], "wrong intervention step")
        obs = apply_event(scene, row)
        check(vector_hash(scene.get_sim_state()) == row["reset_sha"], "wrong intervention reset")
        return obs


def environment(panel, row, root, physics, *, sequential=False):
    check(not sequential or panel in {"regular", "pool", "plus"}, "unsupported scene reuse")
    if panel == "dynamic":
        env = Intervention(row, root)
    else:
        if panel == "plus":
            from pear.envs.libero_plus.env import LiberoPlusEnv

            base = LiberoPlusEnv
            extra = (row["category"],)
        else:
            base = LiberoEnv
            extra = ()

        class Verified(base):
            def _open_scene(self):
                obs = super()._open_scene()
                self.reset_sha = vector_hash(self.scene.get_sim_state())
                if "reset_sha" in row:
                    check(self.reset_sha == row["reset_sha"], "reset drift")
                check(not self.scene.check_success(), "initial state already solved")
                return obs

        cls = Verified
        if sequential:
            from .sequential import Sequential, SequentialPlus

            adapter = SequentialPlus if panel == "plus" else Sequential

            class Resident(adapter, Verified):
                pass

            cls = Resident
        env = cls(row["suite"], row["task_id"], row["trial_id"], *extra)
        if panel == "plus":
            check(env.name == row["name"], "Plus variant changed")
        with env._permissive_torch_load():
            env.initial_sha = vector_hash(env._benchmark().get_task_init_states(env.task_id)[env.trial_id])
        if "initial_sha" in row:
            check(env.initial_sha == row["initial_sha"], "initial state drift")
        env.prefix = []
    check(
        env.SEED == 7 and env.CAMERAS == ("agentview", "wrist") and env.FRAME_SIZE == 512,
        "wrong PEAR protocol",
    )
    env.MAX_STEP_N_BY_SUITE = {**env.MAX_STEP_N_BY_SUITE, env.suite: physics}
    return env
