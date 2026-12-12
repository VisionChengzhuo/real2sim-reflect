"""Verify projected HDF5 actions in live PEAR scenes before accepting any new S1 rows."""

import argparse
import multiprocessing as mp
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pear.agent_loop.episode import Episode
from pear.envs.libero.env import MotionController

from .export import output_rows, read_jsonl, successful
from .io import check, digest, roster, write
from .protocol import canonical, packet
from .scenes import Demonstration, save_views, vector_hash
from .terminal import open_and_clear


def terminal(scene, obs):
    """Treat any unresolved finger contact as uncertain. Only admit conservative releases."""
    gripper = scene.robots[0].gripper
    model, data = scene.sim.model._model, scene.sim.data._data
    names = [name for side in ("left_finger", "right_finger") for name in gripper.important_geoms[side]]
    fingers = {int(model.geom(name).id) for name in names}
    check(len(fingers) == 4 and min(fingers) >= 0, "unexpected gripper")
    contacts = 0
    for hit in data.contact[: data.ncon]:
        a, b = int(hit.geom1), int(hit.geom2)
        if min(a, b) < 0 or (a in fingers) == (b in fingers):
            continue
        other = b if a in fingers else a
        body = model.body(int(model.geom(other).bodyid[0])).name or ""
        if not body.startswith(gripper.naming_prefix):
            contacts += 1
    motor = float(gripper.current_action[0])
    width = float(MotionController._measured_quantities(scene, obs)["width"])
    return dict(
        terminal_motor=motor,
        terminal_width=width,
        finger_contacts=contacts,
        no_release_terminal=not open_and_clear(motor, width, contacts),
    )


def replay(row, folder, *, environment=Demonstration, family="hdf"):
    env = environment(row, folder)
    env.MAX_STEP_N_BY_SUITE = {**env.MAX_STEP_N_BY_SUITE, env.suite: 520}
    episode = Episode(env_args=dict(id=row["id"], suite=row["suite"], task_id=row["task_id"]))
    steps = []
    rows = []
    try:
        result = env.rollout([], None)
        instruction = result["instruction"]
        check(len(row["steps"]) in range(6, 15) and env.SEED == 7, "source length or seed")
        for i, reference in enumerate(row["steps"]):
            before = vector_hash(env.scene.get_sim_state())
            step = dict(state=result["state"], pre_sha=before, **save_views(result["images"], folder, i))
            check(before == vector_hash(env.scene.get_sim_state()), "render changed physics")
            action = reference["action"]
            item = packet(instruction, steps, step)
            item["messages"].append(dict(role="assistant", content=canonical(action)))
            result = env.rollout(episode.actions, action)
            episode.update(result)
            last = i == len(row["steps"]) - 1
            step.update(
                action=action,
                reflection="",
                post_sha=vector_hash(env.scene.get_sim_state()),
                native_sha=vector_hash(result["actions"]),
                native_steps=result["executed"],
                outcome=result["outcome"],
            )
            check(
                step["native_sha"] == reference["native_sha"]
                and step["native_steps"] == reference["native"] > 0,
                "native actions diverged",
            )
            check(
                step["post_sha"] == reference["state_sha"] and step["outcome"] == reference["outcome"],
                "transition diverged",
            )
            check(episode.done is last and episode.success is last, "premature or unsuccessful termination")
            steps.append(step)
            rows.append(item)
        check(
            len(episode.actions) == row["expected_native"]
            and episode.success
            and env.scene.check_success(),
            "unverified success",
        )
        evidence = terminal(env.scene, env.obs)
    finally:
        env._close_scene()
    last_grip = next(
        (s["action"]["gripper"]["width"] for s in reversed(steps) if s["action"]["gripper"]["width"]), 0
    )
    evidence["command_ends_closed"] = last_grip < 0
    check(steps[-1]["outcome"] == "done", "nonterminal trajectory")
    write(
        folder / "trace.json",
        dict(
            success=True,
            instruction=instruction,
            commands=episode.actions,
            steps=steps,
            chunk_rewards=episode.chunk_rewards,
            seed=7,
        ),
    )
    if row.get("diagnostic_only"):
        from .contact import terminal_reason

        check(
            terminal_reason(steps, evidence) == "open_contact", "contact classification changed on replay"
        )
    accepted = (
        not row.get("diagnostic_only")
        and not evidence["command_ends_closed"]
        and not evidence["no_release_terminal"]
    )
    meta = dict(
        suite=row["suite"],
        task=row["task_id"],
        demo=row["demo"],
        success=True,
        start=row["initial_sha"],
        trace_sha=digest(folder / "trace.json"),
        length=len(steps),
        **evidence,
    )
    write(
        folder / "result.json",
        dict(
            meta,
            id=row["id"],
            reset_sha=row["reset"],
            native=len(episode.actions),
            accepted=accepted,
            plan_sha=row["plan_sha"],
            source_sha=row["source_sha"],
        ),
    )
    if not accepted:
        return ("open_contact" if row.get("diagnostic_only") else "uncertain_release"), None
    write(folder / "rows.json", rows)
    frames = [[path, h] for s in steps for path, h in zip(s["images"], s["frame_hashes"], strict=True)]
    proof = dict(
        meta,
        images=frames,
        trajectory=row["id"],
        family=family,
        reset=row["reset"],
        result_sha=digest(folder / "result.json"),
        rows_sha=digest(folder / "rows.json"),
    )
    if "trial_id" in row:
        proof["trial"] = row["trial_id"]
    check(successful(proof) == rows, "failed export audit")
    return "accepted", proof


def worker(job):
    row, root = job
    random.seed(0)
    np.random.seed(0)
    folder = root / row["id"]
    folder.mkdir()
    try:
        reason, proof = replay(row, folder)
    except ValueError as exc:
        reason, proof = "rejected", None
        write(folder / "rejection.json", {"reason": str(exc)})
    print("REPLAY", row["id"], reason, flush=True)
    return reason, proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "protected", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--roster-sha", required=True)
    parser.add_argument("--protected-sha", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--diagnostics-only",
        action="store_true",
        help="Replay only the separate open-contact manifest. Never export training rows.",
    )
    args = parser.parse_args()
    check(
        not os.getenv("CUDA_VISIBLE_DEVICES") and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1", "CPU Mesa only"
    )
    check(
        digest(args.roster) == args.roster_sha and digest(args.protected) == args.protected_sha,
        "input drift",
    )
    rows = roster(args.roster)
    check(args.workers > 0 and (args.limit is None or args.limit > 0), "positive counts")
    rows = rows[: args.limit]
    check(
        all(r.get("diagnostic_only", False) is args.diagnostics_only for r in rows),
        "mixed diagnostic and trainable plans",
    )
    held = {x["sha256"] for x in read_jsonl(args.protected)}
    check(held and len({x["initial_sha"] for x in rows}) == len(rows), "empty exclusion set or duplicates")
    check(not held.intersection(x[k] for x in rows for k in ("initial_sha", "reset")), "protected scene")
    sources = {x["source"]: x["source_sha"] for x in rows}
    with ThreadPoolExecutor(min(args.workers, 4)) as pool:
        verified = dict(zip(sources, pool.map(digest, sources), strict=True))
    check(all(verified[x["source"]] == x["source_sha"] for x in rows), "HDF source drift")
    print("VERIFIED SOURCES", len(sources), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with mp.get_context("fork").Pool(min(args.workers, len(rows)), maxtasksperchild=6) as pool:
        results = pool.map(worker, [(row, args.output) for row in rows], chunksize=1)
    good = [proof for _, proof in results if proof is not None]
    proof_sha = output_rows(args.output / "proof.jsonl", good)
    summary = dict(
        n=len(rows),
        counts=Counter(k for k, _ in results),
        accepted=len(good),
        decisions=sum(x["length"] for x in good),
        tasks=len({(x["suite"], x["task"]) for x in good}),
        by_suite=Counter(x["suite"] for x in good),
        proof_sha=proof_sha,
        roster_sha=args.roster_sha,
        protected_sha=args.protected_sha,
    )
    write(args.output / "summary.json", summary)
    print("REPLAY SUMMARY", summary, flush=True)
    if args.diagnostics_only:
        check(not good and all(k == "open_contact" for k, _ in results), "open-contact replay mismatch")
    else:
        check(good, "zero accepted trajectories")


if __name__ == "__main__":
    main()
