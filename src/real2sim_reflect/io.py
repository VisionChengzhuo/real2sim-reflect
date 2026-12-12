"""Small immutable run records. Incomplete runs never receive a summary."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def check(condition, error):
    if not condition:
        raise ValueError(error)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def encoded(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encoded(value) + "\n")
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def roster(path, shard=None):
    with Path(path).open() as f:
        rows = [json.loads(line) for line in f]
    ids = {row["id"] for row in rows}
    check(
        len(ids) == len(rows) and all(re.fullmatch(r"[\w-]+", key) for key in ids),
        "invalid or duplicate case",
    )
    selected = [r for r in rows if shard is None or r["shard"] == shard]
    check(selected, "empty shard")
    return selected
