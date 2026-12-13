"""Portable E78 student collection and release logic for the second SFT round."""

import base64
import json
from pathlib import Path
from urllib.error import URLError

from .flywheel_gate import reflection_parts, reject_privileged, reject_template, supervised_prefix
from .flywheel_skill import parse_skill, skill_memory
from .inference import request_bytes
from .io import check, digest
from .protocol import ARM, canonical, packet, parse, public, state

MODEL = "s1novqa"
CAMERAS = ("agentview", "wrist")
STUDENT_TURNS = 32
RECOVERY_NATIVE_STEPS = 288
TEACHER_ATTEMPTS = 3
TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
NO_ACTION_FAILURES = frozenset(
    {
        "student_protocol_failure",
        "student_transport_failure",
        "no_native_actions",
        "tier0_executed_no_actions",
    }
)


def observed(parts):
    """Project a PEAR observation onto proprioception and two ordered student views."""
    raw = json.loads(parts[0]["text"].split("\n\n", 1)[0])
    views = {}
    for label, frame in zip(parts[1::2], parts[2::2], strict=True):
        name = label["text"].removeprefix("[").removesuffix("]")
        check(
            label["text"] == f"[{name}]" and frame["type"] == "image" and name not in views,
            "expected unique PEAR camera labels paired with frames",
        )
        views[name] = frame["path"]
    projected = {
        "arm": {axis: raw["arm"][axis] for axis in ARM},
        "gripper": {"width": raw["gripper"]["width"]},
    }
    return {"state": state(projected), "images": [views[camera] for camera in CAMERAS]}


def observed_turn(turn):
    return dict(observed(turn["observation"]), action=turn["action"], outcome=turn["outcome"])


def action_request(instruction, context, parts, *, first, hint=None, memory=None, model=MODEL):
    """Share the evaluation request format and add guidance only to the live user turn."""
    history = [observed_turn(turn) for turn in context[-(4 if first else 6) :]]
    prompt = packet(instruction, history, observed(parts), takeover=first)
    if hint is not None:
        prompt["messages"][1]["content"] += "\nRecovery suggestion: " + public(hint)
    if memory is not None:
        prompt["messages"][1]["content"] += "\nRecovery memory: " + public(memory)
    return prompt, json.loads(request_bytes(prompt, model))


def decode(message, finish, native_schema):
    from pear.agent_loop.protocol import JsonBlockProtocol

    check(
        finish == "stop"
        and not any(message.get(field) for field in ("tool_calls", "reasoning", "reasoning_content")),
        "E78 requires one finished JSON action in the assistant content",
    )
    check(type(message.get("content")) is str, "E78 action content must be text")
    result = parse(message["content"], allow_integer=True)
    JsonBlockProtocol.check_action(result["action"], native_schema)
    return result["action"], result["reflection"]


def load_tokenizer(checkpoint, *, expected_sha256=TOKENIZER_SHA256):
    """Verify the tokenizer before using it to measure Skill text."""
    from tokenizers import Tokenizer

    path = Path(checkpoint) / "tokenizer.json"
    check(not path.is_symlink() and digest(path) == expected_sha256, "tokenizer differs from receipt")
    return Tokenizer.from_file(str(path))


def guidance_request(instruction, parts, directive, *, model=MODEL):
    """Send both original PNGs and student-visible state for a live guidance request."""
    current = observed(parts)
    content = [{"type": "text", "text": json.dumps(current["state"], ensure_ascii=False)}]
    for camera, path in zip(CAMERAS, current["images"], strict=True):
        data = Path(path).read_bytes()
        check(data.startswith(bytes.fromhex("89504e470d0a1a0a")), "guidance view must be PNG")
        url = "data:image/png;base64," + base64.b64encode(data).decode()
        content.extend(
            [{"type": "text", "text": f"[{camera}]"}, {"type": "image_url", "image_url": {"url": url}}]
        )
    content.append({"type": "text", "text": directive})
    return dict(
        model=model,
        seed=0,
        temperature=0,
        max_tokens=128,
        chat_template_kwargs={"enable_thinking": False},
        messages=[
            {"role": "system", "content": "## TASK\n\n" + public(instruction)},
            {"role": "user", "content": content},
        ],
    )


def decode_skill(response, tokenizer, *, model=MODEL):
    (choice,) = response["choices"]
    message = choice["message"]
    check(
        response["model"] == model
        and choice["finish_reason"] == "stop"
        and message.get("role") == "assistant"
        and not message.get("tool_calls")
        and isinstance(message.get("content"), str),
        "student Skill must be a complete standalone reply",
    )
    fields = parse_skill(message["content"], tokenizer)
    for field in fields:
        reject_privileged(public(field))
    return skill_memory(fields, tokenizer)


def recovery_funnel(restore, attempt, hint_for, skill_for, *, retry_statuses):
    """Run tiers from the same replayed anchor. Return status and per-tier attempt evidence.

    The caller records replies and executes native actions. The last Hint
    observation is available to skill_for before the Skill retry is restored.
    """
    attempts = {}

    def run(tier, *, hint=None, memory=None):
        restore()
        result, turns = attempt(tier, hint=hint, memory=memory)
        attempts[tier] = (result, turns)
        if not turns:
            check(not result["success"], "native attempt evidence missing")
            if tier == "tier0":
                check(result["status"] in NO_ACTION_FAILURES | retry_statuses, "unexpected empty Tier 0")
                return "excluded_no_native_actions"
            if result["status"] in retry_statuses:
                return f"{tier}_executed_no_actions"
        if result["success"] or result["status"] not in retry_statuses:
            return result["status"]
        return None

    status = run("tier0")
    if status is not None:
        return status, attempts
    restore()
    hint = hint_for()
    status = run("hint", hint=hint)
    if status is not None:
        return status, attempts
    try:
        memory = skill_for(attempts["hint"][1])
    except (URLError, TimeoutError, RuntimeError):
        return "student_skill_transport_failure", attempts
    except (ValueError, TypeError, KeyError):
        return "student_skill_invalid", attempts
    status = run("skill", memory=memory)
    return ("escalated" if status is None else status), attempts


def training_rows(instruction, preceding, turns, final, proof):
    """Build Swift rows from a verified prefix of a successful teacher recovery.

    The replay adapter verifies image bytes and exact prefix identity before
    calling this projection. The prefix appears only as user context.
    """
    eligible = supervised_prefix(final, proof, turns)
    check(len(preceding) >= 3, "failure prefix lacks three pre-takeover decisions")
    notes = proof["notes"]
    check(any(index in notes for index in range(len(eligible))), "sample contains no verified reflection")
    history = [observed_turn(turn) for turn in preceding[-4:]]
    rows = []
    for index, turn in enumerate(eligible):
        current = observed(turn["observation"])
        reflection = turn["reflection"] or ""
        if index in notes:
            note = notes[index]
            check(
                note["reflection"] == reflection and note["action"] == turn["action"],
                "reflection and native action came from different decisions",
            )
            reflection_parts(reflection)
        else:
            check(not reflection, "unverified reflection in supervised sample")
        row = packet(instruction, history, current, takeover=index == 0)
        reject_privileged(public(row["messages"][-1]["content"].replace("<image>", "")))
        target = canonical(turn["action"], reflection)
        reject_privileged(target)
        row["messages"].append({"role": "assistant", "content": target})
        reject_template(row)
        rows.append(row)
        history.append(dict(current, action=turn["action"], outcome=turn["outcome"]))
    return rows
