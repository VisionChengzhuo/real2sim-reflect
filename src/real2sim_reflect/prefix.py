"""Verify physical histories before admitting a takeover on a failed student rollout."""

import hashlib
import io
import math
import random

from .benchmarks import LONG, SHORT
from .io import check, encoded
from .protocol import packet


def coordinates(state):
    return tuple(state["arm"][k] for k in ("x", "y", "z")) + (state["gripper"]["width"],)


def boundary(steps):
    """Pick the earliest visible stall or reversal with a next observation and room to act."""
    for index in range(2, min(1 + len(steps) // 2, len(steps))):
        prior = steps[index - 1]
        if not prior["valid"] or prior["outcome"] not in {"reached", "stopped"}:
            return None
        if prior["outcome"] == "stopped":
            return index, "stalled/blocked"
        old, before, now = [coordinates(s["state"]) for s in steps[index - 2 : index + 1]]
        if math.hypot(*coordinates(prior["action"])) >= 1 and math.dist(before, now) < 0.25:
            return index, "stalled/blocked"
        if min(math.dist(old, before), math.dist(before, now)) >= 1 and math.dist(old, now) < 0.5:
            return index, "backtrack"
    return None


def proposal(trace):
    """Return only a student packet and provenance. A failed response is never a target."""
    episode, steps = trace["episode"], trace["steps"]
    check(episode["success"] is False and not trace["prefix"], "not a clean student failure")
    if not all(s["valid"] and not s["overflow"] and s["generated"] > 0 for s in steps):
        return None
    hit = boundary(steps)
    if not hit:
        return None
    index, anomaly = hit
    recent = steps[max(0, index - 4) : index]
    prompt = packet(trace["instruction"], recent, steps[index], takeover=True)
    check(len(prompt["images"]) == 2 * (len(recent) + 1), "missing history")
    sha = hashlib.sha256(encoded(prompt).encode()).hexdigest()
    return dict(
        cut=index, anomaly=anomaly, history=len(recent), observations=len(prompt["images"]), packet_sha=sha
    )


def frame_sha(image):
    """Use the exact lossless encoder used when the source observations were frozen."""
    check(image.mode == "RGB" and image.size == (512, 512), "unsupported PEAR view")
    target = io.BytesIO()
    image.save(target, "WEBP", lossless=True, method=1)
    return hashlib.sha256(target.getvalue()).hexdigest()


def compare_observation(observation, step, instruction):
    check(observation["instruction"] == instruction, "changed instruction")
    check(not observation["done"] and observation["state"] == step["state"], "state or terminal drift")
    check(len(observation["images"]) == 2, "missing dual view")
    check([frame_sha(image) for image in observation["images"]] == step["frame_hashes"], "camera drift")


def transition(result, step, commands, reward):
    check(
        result["executed"] == step["native_steps"] == len(result["actions"]) == len(commands) > 0,
        "native action count",
    )
    check(result["actions"] == commands, "controller replay drift")
    check(
        result["outcome"] == step["raw_outcome"]
        and step["outcome"] == ("stopped" if result["outcome"] == "timeout" else result["outcome"]),
        "outcome mismatch",
    )
    check(sum(float(r) for r in result["rewards"]) == reward, "reward mismatch")


def physical_replay(row, trace, root):
    """Recompute both cameras and every native command independently for a PEAR LIBERO episode."""
    import numpy as np
    from pear.agent_loop.episode import Episode

    from .scenes import environment, vector_hash

    random.seed(0)
    np.random.seed(0)
    frozen, steps = trace["episode"], trace["steps"]
    check(
        not trace["prefix"] and len(steps) == frozen["num_chunks"] and all(s["valid"] for s in steps),
        "requires complete controls",
    )
    limits = LONG if row["suite"] == "libero_10" else SHORT
    check(len(steps) <= limits[-1][0], "unexpected decision count")
    check(all(frozen["env"][k] == row[k] for k in ("suite", "task_id", "trial_id", "id")), "wrong trial")
    episode = Episode(env_args=frozen["env"])
    env = environment("pool", row, root, limits[-1][1])
    try:
        obs = env.rollout([], None)
        for i, step in enumerate(steps):
            compare_observation(obs, step, trace["instruction"])
            start = len(episode.actions)
            obs = env.rollout(episode.actions, step["action"])
            transition(
                obs,
                step,
                frozen["actions"][start : start + step["native_steps"]],
                frozen["chunk_rewards"][i],
            )
            episode.update(obs)
            check(
                episode.success is step["success"] and obs["instruction"] == trace["instruction"],
                "execution mismatch",
            )
        check(
            episode.actions == frozen["actions"] and episode.chunk_rewards == frozen["chunk_rewards"],
            "episode history drift",
        )
        check(
            episode.success is frozen["success"] and episode.done is frozen["done"], "episode outcome drift"
        )
        return dict(
            decisions=len(steps),
            images=2 * len(steps),
            native=len(episode.actions),
            native_sha=vector_hash(episode.actions),
        )
    finally:
        env._close_scene()
