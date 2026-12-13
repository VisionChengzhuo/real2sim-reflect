"""Generate candidate PEAR macro actions from training-only LIBERO demonstrations.

Plans are unlabelled until a separate camera replay verifies every native transition.
"""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from pear.envs.libero.env import MotionController as MC
from scipy.spatial.transform import Rotation

from .contact import (
    contact_settings,
    phase_events,
    phase_placements,
    phase_settings,
    placement,
    terminal_reason,
)
from .demonstrations import terminal
from .export import output_rows, read_jsonl
from .io import check, digest, roster, write
from .protocol import ARM
from .scenes import Demonstration, vector_hash


def reduce_path(positions, rotations, signals, slots, advance, vertical, *, early=None):
    """Keep contact boundaries. Spend remaining decisions on high-error bends and lifts."""
    n = len(positions) - 1
    events = {} if early is None else phase_events(signals, positions[:, 2], advance, early)
    if events is None:
        return []
    opening = True
    for i, signal in enumerate(signals if early is None else ()):
        if abs(signal) < 0.5 or opening == (signal < 0):
            continue
        opening = signal < 0
        anchor = i
        if not opening:
            end = min(n, i + advance)
            anchor = i + int(np.argmin(positions[i : end + 1, 2]))
        elif advance:
            anchor = min(n, i + 1)
        if not anchor or anchor in events:
            return []
        events[anchor] = 1 if opening else -1
    # The terminal retreat can be omitted when the last event is the release.
    endpoints = {0, n, *events}
    if events and events[max(events)] > 0 and n - max(events) < 25:
        endpoints.discard(n)
        endpoints.update(events)
    # A simultaneous release uses the pose step itself. Keep separate pinch actions.
    extra = len(events) if early is None else sum(g < 0 for g in events.values())
    while len(endpoints) - 1 + extra < slots:
        order = sorted(endpoints)
        choices = []
        for left, right in zip(order[:-1], order[1:], strict=True):
            if right - left < 3:
                continue
            ids = np.arange(left + 1, right)
            xyz = positions[ids] - positions[left]
            direction = positions[right] - positions[left]
            alpha = np.clip(xyz @ direction / max(float(direction @ direction), 1e-10), 0, 1)
            deviation = xyz - alpha[:, None] * direction
            deviation[:, 2] *= vertical
            span = np.minimum(np.linalg.norm(xyz, axis=1), np.linalg.norm(xyz - direction, axis=1))
            expected = rotations[left] * Rotation.from_rotvec(
                (rotations[left].inv() * rotations[right]).as_rotvec() * alpha[:, None]
            )
            angular = (expected.inv() * rotations[ids]).magnitude()
            quality = np.linalg.norm(deviation, axis=1) + 0.055 * angular + 0.12 * span
            best = int(np.argmax(quality))
            choices.append((float(quality[best]), int(ids[best])))
        if not choices:
            break
        endpoints.add(max(choices)[1])
    if len(endpoints) - 1 + extra > slots:
        return []
    return [(i, events.get(i, 0)) for i in sorted(endpoints - {0})]


def offsets(target, current, width):
    delta = target - current
    delta[3:] = (delta[3:] + np.pi) % (2 * np.pi) - np.pi
    return dict(
        arm={k: round(float(x), 1) + 0.0 for k, x in zip(ARM, delta, strict=True)},
        gripper={"width": round(float(width), 1) + 0.0},
    )


def attempt(env, demo, config, *, phased=False):
    advance, depth, lift, vertical, slots, *adjustments = config
    obs = env._reset_demo()
    scene = env.scene
    reset = vector_hash(scene.get_sim_state())
    xyz, axis, signals = demo
    p, q, _ = MC._tool(obs)
    pos = np.vstack([p, xyz])
    rotations = Rotation.from_rotvec(np.vstack([Rotation.from_quat(q).as_rotvec(), axis]))
    origin, basis = MC._base(scene)
    poses = np.column_stack(
        [(pos - origin) @ basis * 100, [MC._matrix_to_rpy(basis.T @ r) for r in rotations.as_matrix()]]
    )
    early = adjustments[2] if phased else None
    anchors = reduce_path(pos, rotations, signals, slots, advance, vertical, early=early)
    if not anchors:
        return None, "too_many_events"
    steps = []
    spent = 0
    variants = phase_placements(anchors, *adjustments[:2]) if phased else None
    closed_before = False
    for index, grip in anchors:
        goal = poses[index].copy()
        goal[2] += depth if grip < 0 else lift if grip > 0 else 0
        if adjustments:
            delta, combined = next(variants) if phased else placement(grip, closed_before, adjustments)
            goal[:3] += delta
        else:
            combined = False
        closed_before |= grip < 0
        for close in [False, True] if grip and not combined else [False]:
            current = MC._measured_quantities(scene, obs)
            pose = np.array([current[k] for k in ARM])
            width = (8.0 if grip > 0 else 0.0) - current["width"] if close or combined else 0.0
            action = offsets(pose if close else goal, pose, width)
            if not any(action["arm"].values()) and not action["gripper"]["width"]:
                continue
            if spent >= 520:
                return None, "budget"
            with env._no_render():
                obs, commands, rewards, done, outcome = MC(scene, obs, action).move(520 - spent)
            if (
                not commands
                or not np.isfinite(scene.get_sim_state()).all()
                or scene.sim.data._data.warning.number.sum()
            ):
                return None, "unstable"
            spent += len(commands)
            step = dict(
                frame=index,
                action=action,
                native=len(commands),
                native_sha=vector_hash(commands),
                outcome=outcome,
                state_sha=vector_hash(scene.get_sim_state()),
            )
            steps.append(step)
            if done:
                if not scene.check_success() or sum(rewards) <= 0 or outcome != "done":
                    return None, "unsolved"
                if not 6 <= len(steps) <= 14:
                    return None, "length"
                classification = terminal_reason(steps, terminal(scene, obs))
                if classification != "candidate" and not (adjustments and classification == "open_contact"):
                    return None, classification
                return dict(
                    steps=steps, reset=reset, expected_native=spent, configuration=config
                ), classification
            if outcome not in ("reached", "stopped"):
                return None, "stalled"
    return None, "incomplete"


SEARCH = (
    (7, -0.2, 1.6, 1.6, 14),
    (0, -0.4, 1.2, 1.25, 14),
    (12, 0.0, 2.2, 1.8, 14),
    (5, -0.5, 0.0, 2.0, 14),
    (0, 0.1, 2.5, 1.6, 13),
    (4, -0.1, 1.5, 1.0, 13),
    (10, -0.3, 1.0, 1.4, 13),
    (0, -0.2, 0.4, 2.0, 12),
    (12, 0.0, 1.0, 1.2, 14),
    (0, -0.5, 1.8, 0.8, 14),
    (6, 0.2, 1.0, 2.0, 14),
    (2, -0.2, 0.6, 1.25, 14),
)


def search_settings(method, signals):
    if method == "phases":
        return phase_settings()
    return contact_settings(signals) if method == "contact" else SEARCH


def process(job):
    row, root, tries, method = job
    random.seed(0)
    np.random.seed(0)
    env = Demonstration(row, root)
    results = Counter()
    try:
        with h5py.File(row["source"], "r") as f:
            record = f[f"data/demo_{row['demo']}"]
            check(record["dones"][-1] and record["rewards"][-1], "failed source")
            demo = (record["obs/ee_pos"][:], record["obs/ee_ori"][:], record["actions"][:, -1])
        check(len(demo[0]) == len(demo[1]) == len(demo[2]), "unpaired poses")
        env._open_scene()
        options = search_settings(method, demo[2])
        open_contact = None
        for setting in options[:tries]:
            plan, reason = attempt(env, demo, setting, phased=(method == "phases"))
            results[reason] += 1
            if reason == "open_contact":
                open_contact = open_contact or plan
                plan = None
            if plan:
                break
        if not plan and open_contact:
            plan, reason = open_contact, "open_contact"
    finally:
        env._close_scene()
    key = row["id"]
    if plan:
        payload = {
            k: row[k] for k in ("id", "suite", "task_id", "source", "source_sha", "demo", "initial_sha")
        }
        payload.update(plan)
        if reason == "open_contact":
            payload["diagnostic_only"] = True
        write(root / f"{key}.json", payload)
        candidate = dict(
            payload, plan_sha=digest(root / f"{key}.json"), origin="keyframe_search", shard=row["task_id"]
        )
    else:
        candidate = None
    print("SEARCH", key, reason, dict(results), flush=True)
    return candidate, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "protected", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--roster-sha", required=True)
    parser.add_argument("--protected-sha", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--search", choices=("standard", "contact", "phases"), default="standard")
    parser.add_argument("--tries", type=int)
    parser.add_argument("--per-task", type=int, default=50)
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1", "CPU Mesa only"
    )
    limit = len(search_settings(args.search, ()))
    if args.tries is None:
        args.tries = limit
    check(1 <= args.tries <= limit and args.workers > 0 and args.per_task > 0, "invalid search size")
    check(
        digest(args.roster) == args.roster_sha and digest(args.protected) == args.protected_sha,
        "inputs changed",
    )
    held = {r["sha256"] for r in read_jsonl(args.protected)}
    selected = []
    by_task = Counter()
    sources = {}
    for r in roster(args.roster):
        check(held and r["initial_sha"] not in held, "protected initial state")
        key = (r["suite"], r["task_id"])
        if by_task[key] >= args.per_task:
            continue
        if r["source"] not in sources:
            sources[r["source"]] = digest(r["source"])
        check(sources[r["source"]] == r["source_sha"], "HDF source mismatch")
        by_task[key] += 1
        selected.append(r)
    check(len({x["initial_sha"] for x in selected}) == len(selected), "duplicate scene")
    args.output.mkdir(exist_ok=False, parents=True)
    counts = Counter()
    candidates = []
    contacts = []
    with mp.get_context("fork").Pool(min(len(selected), args.workers), maxtasksperchild=8) as pool:
        for item, stats in pool.imap(
            process, [(row, args.output, args.tries, args.search) for row in selected]
        ):
            counts.update(stats)
            if item and item["reset"] not in held:
                (contacts if item.get("diagnostic_only") else candidates).append(item)
    receipt = dict(
        tested=len(selected),
        candidates=len(candidates),
        open_contacts=len(contacts),
        open_contact_sha=output_rows(args.output / "open_contacts.jsonl", contacts),
        contacts_by_task=Counter(q["suite"] + "-" + str(q["task_id"]) for q in contacts),
        training=False,
        search=args.search,
        try_limit=args.tries,
        protected_sha=args.protected_sha,
        by_suite_task=Counter((q["suite"] + "-" + str(q["task_id"])) for q in candidates),
        attempts=counts,
        by_task=Counter(q["task_id"] for q in candidates),
        source_sha=args.roster_sha,
        sha256=output_rows(args.output / "plans.jsonl", candidates),
    )
    write(args.output / "summary.json", receipt)
    print("PROJECTED", receipt, flush=True)


if __name__ == "__main__":
    main()
