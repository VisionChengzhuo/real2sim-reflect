"""Replan the final release of uncertain native demonstrations and independently replay the result."""

import argparse
import collections
import hashlib
import multiprocessing as mp
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pear.envs.libero.env import LiberoEnv, MotionController

from .curate import released
from .demonstrations import replay, terminal
from .export import checked, output_rows, read_jsonl, successful
from .io import check, digest, encoded, roster, write
from .native_views import reset_images
from .partitions import verify_scenes
from .release_plans import alternatives, split_placement, withdraw
from .scenes import Demonstration, vector_hash

SEARCHES = {"original": alternatives, "split": split_placement, "withdraw": withdraw}


class Native(Demonstration):
    """PEAR trial reset and control with a separate camera for recording."""

    def __init__(self, row, root):
        LiberoEnv.__init__(self, row["suite"], row["task_id"], row["trial_id"])
        self.row = row
        self.root = root
        self.prefix = []
        self.executed = []
        self.mirror = LiberoEnv(self.suite, self.task_id, self.trial_id)
        with self._permissive_torch_load():
            self.initial = self._benchmark().get_task_init_states(self.task_id)[self.trial_id]
        check(vector_hash(self.initial) == row["initial_sha"], "initial state drift")

    def _open_scene(self):
        obs = LiberoEnv._open_scene(self)
        check(vector_hash(self.scene.get_sim_state()) == self.row["reset"], "native reset drift")
        check(not self.scene.check_success(), "initial success")
        return obs

    def _views(self):
        if not self.executed:
            # PEAR renders the last stabilization step. Resetting a second renderer
            # to the same coordinates can produce a different camera observation.
            return reset_images(self.obs, self.CAMERAS, self.OBSERVATION_KEY_BY_CAMERA, self.FRAME_SIZE)
        return super()._views()

    def rollout(self, history, action):
        if action is None:
            return super().rollout(history, action)
        with self._no_render():
            return super().rollout(history, action)


def numeric_reset(env):
    """Use a camera-free simulation for search. Recheck every reset and replay with fresh rendering."""
    if not isinstance(env, Native):
        return env._open_scene() if env.scene is None else env._reset_demo()
    from libero.libero.envs.env_wrapper import ControlEnv

    env._close_scene()
    env.scene = ControlEnv(
        use_camera_obs=False,
        has_offscreen_renderer=False,
        has_renderer=False,
        bddl_file_name=env._benchmark().get_task_bddl_file_path(env.task_id),
        camera_heights=512,
        camera_widths=512,
        hard_reset=False,
    )
    env.scene.seed(env.SEED)
    env.scene.reset()
    env.scene.set_init_state(env.initial.copy())
    for _ in range(env.STABILIZATION_STEP_N):
        obs = env._step(env.STABILIZATION_ACTION)
    if vector_hash(env.scene.get_sim_state()) != env.row["reset"]:
        return env._open_scene()
    check(not env.scene.check_success(), "initial success")
    return obs


def attempt(env, previous, first, actions):
    obs = numeric_reset(env)
    scene = env.scene
    steps = []
    cap = min(520, env.MAX_STEP_N_BY_SUITE[env.suite])
    spent = 0
    for i, action in enumerate(actions):
        with env._no_render():
            obs, commands, rewards, done, outcome = MotionController(scene, obs, action).move(cap - spent)
        if (
            not commands
            or scene.sim.data._data.warning.number.sum()
            or not np.isfinite(scene.get_sim_state()).all()
        ):
            return None
        spent += len(commands)
        step = dict(
            action=action,
            native=len(commands),
            native_sha=vector_hash(commands),
            outcome=outcome,
            state_sha=vector_hash(scene.get_sim_state()),
        )
        if i < first:
            ref = previous[i]
            check(
                step["native_sha"] == ref["native_sha"]
                and step["state_sha"] == ref["post_sha"]
                and outcome == ref["outcome"],
                "unchanged prefix diverged",
            )
        steps.append(step)
        if done:
            if not (
                scene.check_success() and outcome == "done" and sum(rewards) > 0 and 6 <= len(steps) <= 14
            ):
                return None
            last = next(
                (
                    s["action"]["gripper"]["width"]
                    for s in reversed(steps)
                    if s["action"]["gripper"]["width"]
                ),
                0,
            )
            if last < 0 or terminal(scene, obs)["no_release_terminal"]:
                return None
            return dict(steps=steps, expected_native=spent, changed_from=first)
        if outcome not in {"reached", "stopped"} or spent >= cap:
            return None
    return None


def worker(job):
    proof, root, reference, search = job
    random.seed(0)
    np.random.seed(0)
    successful(proof)
    previous = checked(Path(proof["images"][0][0]).parent / "trace.json", proof["trace_sha"])["steps"]
    row = dict(
        id=proof["trajectory"],
        suite=proof["suite"],
        task_id=proof["task"],
        demo=None,
        initial_sha=proof["start"],
        reset=proof["reset"],
        source_sha=proof["trace_sha"],
    )
    check(Path(row["id"]).name == row["id"] and not row["id"].startswith("."), "unsafe trajectory name")
    folder = root / row["id"]
    folder.mkdir()
    if reference is None:
        row["trial_id"] = proof["trial"]
        environment = Native
        family = "astra_replanned"
    else:
        check(
            all(reference[k] == row[k] for k in ("id", "suite", "task_id", "initial_sha"))
            and reference["demo"] == proof["demo"],
            "wrong demonstration",
        )
        row.update(demo=reference["demo"], source=reference["source"], source_sha=reference["source_sha"])
        environment = Demonstration
        family = "hdf"
    row["parent"] = proof["trace_sha"]
    env = environment(row, folder)
    if reference is not None:
        env.MAX_STEP_N_BY_SUITE = {**env.MAX_STEP_N_BY_SUITE, env.suite: 520}
    tries = 0
    plan = None
    try:
        propose = SEARCHES[search]
        for first, actions in propose(previous):
            tries += 1
            plan = attempt(env, previous, first, actions)
            if plan:
                break
    finally:
        env._close_scene()
    if not plan:
        write(folder / "rejected.json", dict(tries=tries, parent=proof["trace_sha"]))
        print("UNRESOLVED", row["id"], tries, flush=True)
        return None
    row.update(plan, plan_sha=hashlib.sha256(encoded(plan).encode()).hexdigest())
    write(folder / "plan.json", row)
    reason, replacement = replay(row, folder, environment=environment, family=family)
    check(reason == "accepted" and released(replacement), "repeated release diverged")
    replacement.update(parent=proof["trace_sha"], changed_from=plan["changed_from"])
    print("RECOVERED", row["id"], tries, flush=True)
    return replacement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("proof", "rosters", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--proof-sha", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--hdf", type=Path)
    parser.add_argument("--hdf-sha")
    parser.add_argument("--suite", action="append")
    parser.add_argument("--release-search", choices=tuple(SEARCHES), default="original")
    parser.add_argument("--reserve", nargs=2, action="append", default=[], metavar=("ROSTER", "SHA256"))
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1", "CPU Mesa only"
    )
    check(digest(args.proof) == args.proof_sha and args.workers > 0, "input drift")
    proofs = list(read_jsonl(args.proof))
    check(
        len({p["start"] for p in proofs}) == len({p["trajectory"] for p in proofs}) == len(proofs),
        "duplicate proof",
    )
    separation = verify_scenes(proofs, args.rosters, args.reserve)
    family = "hdf" if args.hdf else "astra"
    candidates = [
        p
        for p in proofs
        if p["family"] == family and not released(p) and (not args.suite or p["suite"] in args.suite)
    ]
    # Interleave tasks so a pilot includes different kinds of terminal motion.
    candidates.sort(key=lambda p: p["start"])
    references = {}
    check(candidates and (args.limit is None or args.limit > 0), "no candidates")
    rows = candidates[: args.limit]
    if args.hdf:
        check(digest(args.hdf) == args.hdf_sha, "unverified demonstration roster")
        index = {r["id"]: r for r in roster(args.hdf)}
        references = {r["trajectory"]: index[r["trajectory"]] for r in rows}
        names = sorted({r["source"] for r in references.values()})
        with ThreadPoolExecutor(min(3, args.workers)) as pool:
            hashes = dict(zip(names, pool.map(digest, names), strict=True))
        check(
            all(hashes[r["source"]] == r["source_sha"] for r in references.values()),
            "corrupt demonstration",
        )
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.get_context("fork").Pool(min(len(rows), args.workers), maxtasksperchild=4) as pool:
        results = pool.map(
            worker,
            [(r, args.output, references.get(r["trajectory"]), args.release_search) for r in rows],
            chunksize=1,
        )
    fixes = {q["start"]: q for q in results if q is not None}
    revised = [fixes.get(p["start"], p) for p in proofs]
    for p, q in zip(proofs, revised, strict=True):
        if p is not q:
            check(
                p["trace_sha"] == q["parent"] and p["reset"] == q["reset"] and released(q),
                "wrong replacement",
            )
    check(verify_scenes(revised, args.rosters, args.reserve) == separation, "changed scene partition")
    manifest = output_rows(args.output / "proof.jsonl", revised)
    write(
        args.output / "summary.json",
        dict(
            source=args.proof_sha,
            search=args.release_search,
            separation=separation,
            hdf=args.hdf_sha,
            proof_sha=manifest,
            candidates=len(candidates),
            tested=len(rows),
            replaced=len(fixes),
            accepted_by_suite=collections.Counter(p["suite"] for p in fixes.values()),
            uncertain=sum(not released(p) for p in revised),
            closed=sum(p["command_ends_closed"] for p in revised),
        ),
    )
    print("DONE", len(rows), len(fixes), manifest, flush=True)


if __name__ == "__main__":
    main()
