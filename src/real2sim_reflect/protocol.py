"""Shared, student-visible interface for SFT, recovery and closed-loop evaluation."""

import json
import math
import re
import unicodedata

from .io import check, encoded

ARM = ("x", "y", "z", "roll", "pitch", "yaw")
PROMPT = """Control a robot using its front and wrist RGB views. Execute the task below with one relative end-effector action per turn. The arm uses the robot base frame. Positive x moves forward, positive y moves left and positive z moves up. x, y, z and gripper width changes use centimeters. Roll, pitch and yaw changes use radians. Increase width to open, decrease to close, or use zero to hold. Observe the new state and the outcome after each action.
Return only a JSON object in exactly this key order, with one decimal place for every number.
{"reflection":"","action":{"arm":{"x":0.0,"y":0.0,"z":0.0,"roll":0.0,"pitch":0.0,"yaw":0.0},"gripper":{"width":0.0}}}
Keep reflection empty on ordinary steps. Only after a visible failure, disruption, blockage or backtrack, briefly describe the visual issue and the correcting move in at most 25 words. Do not estimate numeric distances in the reflection."""

PRIVATE = re.compile(
    r"measured[\W_]*scene[\W_]*evidence|offset[\W_]*cm|ground[_ -]?truth|(?:visual|teacher)[\s_-]*hint"
    r"|grounding|<\||</?think>|(?:privileged|teacher|hint|qpos|qvel|sim[_ -]?state|joint0|(?:native|pre|post)[_ -]?sha)\b",
    re.I,
)
UNITS = re.compile(
    r"(?<![a-z])(?:[cm]\s*\.?\s*m|(?:centi|milli)[ -]?met(?:er|re)s?)(?![a-z])|厘\s*米|毫\s*米|公\s*分|公\s*厘",
    re.I,
)


def public(text):
    check(isinstance(text, str), "string expected")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
    check(
        not PRIVATE.search(normalized) and "<image>" not in normalized.lower(), "privileged or control text"
    )
    return normalized


def reflection(text):
    clean = public(text)
    check(
        not UNITS.search(clean)
        and not any(c.isnumeric() for c in clean)
        and len(clean.split()) <= 25
        and (not text or clean.strip()),
        "reflection must be short and qualitative",
    )
    return text


def _number(token):
    check(re.fullmatch(r"-?(?:0|[1-9][0-9]*)\.[0-9]", token), "action needs one decimal")
    value = float(token)
    check(math.isfinite(value), "non-finite action")
    return value


def _unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate key")
    return obj


def parse(raw, *, allow_integer=False):
    # Collection can preserve the value of an integer literal without
    # rounding it. Official evaluation still requires one decimal place.
    def integer(token):
        return _number(token + ".0" if allow_integer else token)

    obj = json.loads(
        raw, parse_float=_number, parse_int=integer, parse_constant=_number, object_pairs_hook=_unique
    )
    check(type(obj) is dict and list(obj) == ["reflection", "action"], "response schema")
    reflection(obj["reflection"])
    action = obj["action"]
    check(type(action) is dict and list(action) == ["arm", "gripper"], "action schema")
    for key, fields in (("arm", ARM), ("gripper", ("width",))):
        block = action[key]
        check(
            type(block) is dict
            and tuple(block) == fields
            and all(type(v) is float for v in block.values()),
            "7-DoF schema",
        )
    return obj


def canonical(action, text=""):
    check(
        set(action) == {"arm", "gripper"}
        and set(action["arm"]) == set(ARM)
        and set(action["gripper"]) == {"width"},
        "action keys",
    )

    def scalar(v):
        check(type(v) in (int, float) and math.isfinite(v) and round(v, 1) == v, "action precision")
        return float(v) + 0.0

    ordered = {
        "arm": {k: scalar(action["arm"][k]) for k in ARM},
        "gripper": {"width": scalar(action["gripper"]["width"])},
    }
    return encoded({"reflection": reflection(text), "action": ordered})


def state(obj):
    check(
        set(obj) == {"arm", "gripper"} and set(obj["arm"]) == set(ARM) and set(obj["gripper"]) == {"width"},
        "state schema",
    )
    values = [*obj["arm"].values(), obj["gripper"]["width"]]
    check(all(type(x) in (int, float) and math.isfinite(x) for x in values), "state values")
    return {"arm": {k: obj["arm"][k] for k in ARM}, "gripper": {"width": obj["gripper"]["width"]}}


def _compact(value):
    v = state(value)
    return ",".join(f"{x:.1f}" for x in [*(v["arm"][k] for k in ARM[:3]), v["gripper"]["width"]])


def packet(instruction, history, current, *, takeover=False):
    """Only projected observations can reach the student. History never becomes an assistant turn."""
    check(public(instruction).strip(), "empty instruction")
    lines = ["Task: " + instruction]
    recent = history[-6:]
    memories = [reflection(row["reflection"]) for row in recent if row.get("reflection")]
    lines.extend("Earlier reflection: " + text for text in memories[-2:])
    images = []
    if takeover:
        check(2 <= len(history) <= 4, "takeover needs two to four 27B steps")
    for i, row in enumerate(recent):
        outcome = row["outcome"]
        check(outcome in ("reached", "stopped"), "nonterminal outcome required")
        show = (lambda value: encoded(state(value))) if takeover else _compact
        lines.append(
            f"[t-{len(recent) - i}] state({show(row['state'])}) -> action({show(row['action'])}) -> outcome({outcome})"
        )
        if takeover:
            check(len(row["images"]) == 2, "missing takeover frames")
            lines.append("Prior front and wrist: <image><image>")
            images.extend(row["images"])
    if recent and not takeover:
        check(len(recent[-1]["images"]) == 2, "missing previous frames")
        lines.append("Previous front and wrist: <image><image>")
        images.extend(recent[-1]["images"])
    check(len(current["images"]) == 2, "two current views required")
    lines.extend(
        ["Current front and wrist: <image><image>", "Current state: " + encoded(state(current["state"]))]
    )
    images.extend(current["images"])
    return {
        "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": "\n".join(lines)}],
        "images": images,
    }
