"""Turn reviewed takeovers into short, auditable memories for *later* episodes.

The online detector sees completed transitions only. It can mark a repeated
command cycle, never infer a failed grasp from pose alone. Authoring takes
place after terminal replay and both reviews. No method writes training data.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256

from .flywheel_skill import MEMORY_HEADER
from .io import check, encoded
from .protocol import ARM, canonical, public, reflection, state

TIERS = ("tier0", "hint", "skill")
RETRYABLE = frozenset({"turn_limit", "recovery_native_budget"})
AXES = {
    "x": ("后移", "前移"),
    "y": ("右移", "左移"),
    "z": ("下放", "抬升"),
    "roll": ("负向滚转", "正向滚转"),
    "pitch": ("负向俯仰", "正向俯仰"),
    "yaw": ("负向偏航", "正向偏航"),
    "width": ("闭合夹爪", "张开夹爪"),
}


def fingerprint(obj):
    return sha256(encoded(obj).encode()).hexdigest()


def _same_start(a, b):
    # In this protocol, translation and gripper state use cm, angles use rad.
    return abs(a["gripper"]["width"] - b["gripper"]["width"]) <= 0.5 and all(
        abs(a["arm"][k] - b["arm"][k]) <= (0.5 if k in ARM[:3] else 0.05) for k in ARM
    )


def _same_transition(a, b):
    return (
        a["action"] == b["action"] and a["outcome"] == b["outcome"] and _same_start(a["state"], b["state"])
    )


def _row(item):
    # Whitelist instead of copying sensor paths, teacher prompts or private state.
    check(item["outcome"] in ("reached", "stopped", "budget", "done"), "unknown outcome")
    canonical(item["action"], item.get("reflection", ""))
    return {
        "state": state(item["state"]),
        "action": deepcopy(item["action"]),
        "outcome": item["outcome"],
        "reflection": item.get("reflection", ""),
    }


class CycleDetector:
    """Signal once two consecutive blocks match AND the observed hand returns.

    Store only the last two windows. A signal is an invitation to reconsider,
    never authority to skip real interaction, to label success, or to escalate.
    """

    def __init__(self, max_period=6):
        check(type(max_period) is int and 1 <= max_period <= 12, "invalid period")
        self.period = max_period
        self.rows = []
        self.count = 0
        self.ended = False

    def push(self, item, after):
        check(not self.ended, "episode already ended")
        current = _row(item)
        next_state = state(after)
        self.rows = [*self.rows, current][-2 * self.period :]
        self.count += 1
        self.ended = current["outcome"] in ("done", "budget")
        if self.ended:
            return None
        for k in range(1, len(self.rows) // 2 + 1):
            a, b = self.rows[-2 * k : -k], self.rows[-k:]
            if any(t["reflection"] for t in a + b):
                continue
            if not all(_same_transition(x, y) for x, y in zip(a, b, strict=True)):
                continue
            if _same_start(a[0]["state"], next_state) and _same_start(b[0]["state"], next_state):
                return {"start": self.count - 2 * k, "period": k, "observed_after": self.count}
        return None


def compact_attempt(rows, *, status):
    """Summarize repetitive actions within one failed tier, preserving the endpoint.

    This is the audit view. The first block and latest state/outcome survive.
    The final budget event may interrupt a block. It is always retained. The
    count of exact command repeats is separate from observed pose cycles.
    """
    check(status in RETRYABLE and rows, "only an executed, retryable failure")
    data = [_row(item) for item in rows]
    check(all(x["outcome"] in ("reached", "stopped") for x in data[:-1]), "step after terminal")
    check(data[-1]["outcome"] != "done", "cannot compress success as failure")
    check(data[-1]["outcome"] != "budget" or status == "recovery_native_budget", "budget mismatch")
    detector = CycleDetector()
    cursor = 0
    cycles = []
    kept = []
    for i, row in enumerate(data[:-1]):
        event = detector.push(row, data[i + 1]["state"])
        if event is None or event["start"] < cursor:
            continue
        left, k = event["start"], event["period"]
        right = i + 1
        while right + k <= len(data):
            copy = data[right : right + k]
            if any(t["reflection"] for t in copy):
                break
            # Identical actions at the same pre-action poses count as another
            # command block. Keep a distinct terminal outcome explicitly.
            if not all(
                a["action"] == b["action"]
                and _same_start(a["state"], b["state"])
                and (a["outcome"] == b["outcome"] or b["outcome"] == "budget")
                for a, b in zip(data[left : left + k], copy, strict=True)
            ):
                break
            if right + k < len(data) and not _same_start(data[left]["state"], data[right + k]["state"]):
                break
            right += k
        kept.extend(range(cursor, left + k))
        kept.append(right - 1)
        cycles.append({**event, "command_blocks": (right - left) // k, "end": right - 1})
        cursor = right
    kept.extend(range(cursor, len(data)))
    return {
        "status": status,
        "executed": len(data),
        "cycles": cycles,
        "retained": kept,
        "omitted": len(data) - len(kept),
        "rows": [data[i] for i in kept],
    }


def alignment(step):
    """Exact Chinese action clause for the reviewed E78 examples. Fail closed."""
    text = reflection(step["reflection"])
    check(len(text) <= 90, "reflection too long")
    canonical(step["action"], text)
    before, separator, clause = text.partition("。立即")
    check(
        before.strip() and "立即" not in before and separator and clause.endswith("。"),
        "missing diagnosis or correction",
    )
    terms = clause[:-1].split("、")
    values = {**step["action"]["arm"], **step["action"]["gripper"]}
    expected = {AXES[k][int(v > 0)] for k, v in values.items() if v}
    check(
        expected and len(terms) == len(expected) and set(terms) == expected, "correction contradicts action"
    )
    return terms


def count_tokens(tokenizer, text):
    result = tokenizer.encode(text, add_special_tokens=False)
    return len(getattr(result, "ids", result))


@dataclass(frozen=True)
class Lesson:
    """Concise author-supplied wording from the reviewed failure and correction."""

    object: str
    when: str
    instead: str
    verify: str

    def text(self):
        fields = (self.object, self.when, self.instead, self.verify)
        for value in fields:
            check(
                isinstance(value, str) and value and value == value.strip() == public(value),
                "field missing or changed",
            )
            reflection(value)
            check(
                not any(c in value for c in "<>{}[]…\n\r\t") and value.isprintable() and "..." not in value,
                "invalid field",
            )
        lines = [
            MEMORY_HEADER,
            f"[场景/对象] {self.object}",
            f"[失败教训] {self.when}",
            f"[可执行Skill] {self.instead}，{self.verify}。",
        ]
        return "\n".join(lines)

    def render(self, tokenizer):
        text = self.text()
        for version in (text, public(text)):
            check(40 <= count_tokens(tokenizer, version) <= 60, "rewrite whole fields to fit memory")
        return text


def check_takeover(failures, steps, *, critical, verdict, require_batch_pass=True, gate_mode="legacy"):
    """Create a review artifact after verification, never in the source prompt.

    verdict must be derived from the caller's independent, bound audit receipts.
    This pure function checks consistency, not the authenticity of those receipts.
    """
    check(isinstance(verdict, Mapping), "missing review")
    required_keys = (
        ("train_only", "terminal_replayed", "review_pass", "batch_pass", "risk_clear")
        if require_batch_pass
        else ("train_only", "terminal_replayed", "review_pass", "risk_clear")
    )
    for key in required_keys:
        check(verdict.get(key) is True, f"missing {key}")
    if not require_batch_pass:
        check(verdict.get("publish_blocked") is True, "missing publish_blocked")
    check(verdict.get("source_hash") == fingerprint([failures, steps]), "reviewed sequence changed")
    check(steps and steps[-1]["outcome"] == "done", "missing terminal success")
    check(all(t["outcome"] in ("reached", "stopped") for t in steps[:-1]), "teacher terminal order")
    check(tuple(failures) == TIERS, "failed tiers out of order")
    attempts = {}
    for tier, item in failures.items():
        check(item["success"] is False, "student success before takeover")
        attempts[tier] = compact_attempt(item["steps"], status=item["status"])
    states = [attempts[t]["rows"][0]["state"] for t in TIERS]
    check(all(x == steps[0]["state"] for x in states), "different hand pose on reset")
    verified = [_row(item) for item in steps]
    check(verified == steps, "extra fields in takeover")
    observed = [i for i, item in enumerate(verified) if item["reflection"]]
    check(observed == critical and observed and observed[0] == 0, "missing or extra critical reflection")
    check(all(type(i) is int for i in critical), "critical indices")
    check(type(verdict.get("perturbed")) is bool, "perturbation status required")
    check(gate_mode in ("legacy", "s64_critical_state"), "unknown gate mode")
    if gate_mode == "s64_critical_state":
        lower, upper = (1, 6) if verdict["perturbed"] else (1, 3)
    else:
        lower, upper = (3, 6) if verdict["perturbed"] else (1, 3)
    check(lower <= len(observed) <= upper, "reflection count")
    signals = [{"step": i, "moves": alignment(verified[i])} for i in critical]
    return attempts, signals


def after_takeover(failures, steps, lesson, *, critical, verdict, tokenizer, observers=None):
    """Record a post-terminal lesson. Without camera evidence, retain every action.

    For an online application, pass a separate ObservedAttempt per failed tier.
    The pose-only estimate is a diagnostic never used as the retained context.
    """
    attempts, signals = check_takeover(failures, steps, critical=critical, verdict=verdict)
    if observers is None:
        observers = {}
    check(isinstance(observers, Mapping) and set(observers) <= set(TIERS), "unknown observer")
    contexts = {}
    for tier, attempt in failures.items():
        if tier in observers:
            contexts[tier] = observers[tier].failed(attempt)
            continue
        rows = [_row(s) for s in attempt["steps"]]
        contexts[tier] = {
            "status": attempt["status"],
            "executed": len(rows),
            "retained": list(range(len(rows))),
            "rows": rows,
            "latest_state": None,
            "events": [],
            "omitted": 0,
        }
    text = lesson.render(tokenizer)
    return {
        "scope": "review_only",
        "training_published": False,
        "live_injection": False,
        "retained_failure_context": contexts,
        "pose_only_diagnostic": {
            tier: {k: v for k, v in item.items() if k != "rows"} for tier, item in attempts.items()
        },
        "critical": signals,
        "memory": text,
        "tokens": count_tokens(tokenizer, text),
    }
