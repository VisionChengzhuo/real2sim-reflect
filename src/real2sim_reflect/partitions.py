"""Keep evaluation and recovery scenes out of supervised training."""

import hashlib
import json
import re
from pathlib import Path

from .io import check


def state(row, field):
    value = row.get(field)
    check(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), f"invalid {field}")
    return value


def verify_scenes(proofs, rosters, reserved=()):
    """Bind the exact roster bytes and reject collisions across either state field."""
    excluded = set()
    evidence = {"panels": {}, "reserved": []}

    def hold(path, expected=None):
        blob = Path(path).read_bytes()
        identity = hashlib.sha256(blob).hexdigest()
        if expected is not None:
            check(identity == expected, "changed reserved roster")
        lines = blob.splitlines()
        check(lines, "empty exclusion roster")
        for line in lines:
            row = json.loads(line)
            excluded.update((state(row, "initial_sha"), state(row, "reset_sha")))
        return {"sha256": identity, "rows": len(lines)}

    for panel in ("regular", "plus", "dynamic"):
        evidence["panels"][panel] = hold(Path(rosters) / f"{panel}.jsonl")
    for path, expected in reserved:
        check(
            isinstance(expected, str) and re.fullmatch("[a-f0-9]{64}", expected),
            "missing reserved roster digest",
        )
        evidence["reserved"].append(hold(path, expected))

    present = set()
    for row in proofs:
        check(row.get("success") is True, "unverified trajectory")
        check(row.get("diagnostic_only", False) is False, "diagnostic trajectory")
        pair = {state(row, "start"), state(row, "reset")}
        check(not excluded.intersection(pair), "held-out or reserved scene")
        check(not present.intersection(pair), "repeated training scene")
        present.update(pair)
    check(present, "empty training pool")
    return dict(evidence, excluded_states=len(excluded), checked_states=len(present), overlap=0)
