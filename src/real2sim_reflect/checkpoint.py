"""Audit full BF16 ms-swift checkpoints on CPU without deserializing training state."""

import argparse
import hashlib
import json
import math
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .io import check, digest, read, write

INDEX = "model.safetensors.index.json"


def unique(pairs):
    obj = dict(pairs)
    check(len(pairs) == len(obj), "duplicate JSON key")
    return obj


def file_in(root, name):
    check(Path(name).name == name and not name.startswith("."), "unsafe file name")
    path = root / name
    check(path.is_file() and not path.is_symlink(), "missing or linked checkpoint file")
    return path


def scan_shard(root, name, names):
    import numpy as np

    path = file_in(root, name)
    before = path.stat()
    hashes = {}
    whole = hashlib.sha256()
    with path.open("rb") as f:

        def take(count):
            data = f.read(count)
            check(len(data) == count, "truncated shard")
            whole.update(data)
            return data

        header_length = struct.unpack("<Q", take(8))[0]
        check(0 < header_length <= 64 << 20, "invalid header length")
        header = json.loads(take(header_length), object_pairs_hook=unique)
        header.pop("__metadata__", None)
        check(set(header) == names, "shard and index disagree")
        offset = 0
        for key in sorted(header, key=lambda k: header[k]["data_offsets"]):
            item = header[key]
            shape = item["shape"]
            check(isinstance(shape, list) and all(type(i) is int and i > 0 for i in shape), "bad shape")
            size = math.prod(shape) * 2
            check(item["dtype"] == "BF16", "expected BF16")
            check(item["data_offsets"] == [offset, offset + size], "invalid tensor span")
            h = hashlib.sha256()
            remaining = size
            while remaining:
                data = take(min(remaining, 8 << 20))
                words = np.frombuffer(data, dtype="<u2")
                check(not np.any((words & 0x7F80) == 0x7F80), "non-finite BF16 weight")
                h.update(data)
                remaining -= len(data)
            hashes[key] = [shape, h.hexdigest()]
            offset += size
        check(not f.read(1), "trailing shard data")
    after = path.stat()
    check(
        (before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_ino, after.st_size, after.st_mtime_ns),
        "shard changed while reading",
    )
    return hashes, offset, {"bytes": after.st_size, "sha256": whole.hexdigest()}


def scan(root, workers=2):
    check(1 <= workers <= 8, "invalid reader count")
    index = file_in(root, INDEX)
    data = index.read_bytes()
    manifest = json.loads(data, object_pairs_hook=unique)
    mapping = manifest["weight_map"]
    check(mapping and all(isinstance(k, str) and k for k in mapping), "invalid tensor list")
    names = set(mapping.values())
    check(all(re.fullmatch(r"model-\d+-of-\d+\.safetensors", n) for n in names), "invalid shard name")
    check(names == {p.name for p in root.glob("*.safetensors")}, "unindexed or absent shard")
    files = {INDEX: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
    weights = {}
    total = 0
    with ThreadPoolExecutor(workers) as pool:
        jobs = {
            n: pool.submit(scan_shard, root, n, {k for k, v in mapping.items() if v == n})
            for n in sorted(names)
        }
        for name, job in jobs.items():
            hashes, size, files[name] = job.result()
            weights.update(hashes)
            total += size
    check(total == manifest["metadata"]["total_size"], "incorrect total weight size")
    check(data == index.read_bytes(), "index changed while reading")
    return {"files": files, "weights": weights, "model_bytes": total}


def compare(base, trained):
    """Qwen dense VL training excludes the base model's optional multi-token prediction head."""
    original, result = base["weights"], trained["weights"]
    expected = {k for k in original if not k.startswith("mtp.")}
    check(set(result) == expected, "model key set mismatch")
    counts = {"frozen_vision": 0, "updated_merger": 0, "updated_text": 0}
    for name, (shape, sha) in result.items():
        check(shape == original[name][0], "shape mismatch")
        updated = sha != original[name][1]
        if name.startswith("model.visual.merger."):
            counts["updated_merger"] += int(updated)
        elif name.startswith("model.visual."):
            check(not updated, "frozen vision weights changed")
            counts["frozen_vision"] += 1
        elif name.startswith(("model.language_model.", "lm_head.")):
            counts["updated_text"] += int(updated)
        else:
            raise ValueError("unrecognized parameter group")
    check(all(counts.values()), "missing training updates or frozen vision weights")
    return {**counts, "keys": len(expected), "excluded_mtp": len(original) - len(expected)}


def trainer_state(root, epoch, step):
    path = file_in(root, "trainer_state.json")
    state = read(path)
    check(
        epoch > 0
        and step > 0
        and state["global_step"] == step
        and math.isclose(state["epoch"], epoch, abs_tol=1e-5),
        "wrong checkpoint",
    )
    logs = [r for r in state["log_history"] if "loss" in r]
    steps = [r["step"] for r in logs]
    check(
        steps and steps == sorted(set(steps)) and steps[0] > 0 and steps[-1] <= step, "invalid training log"
    )
    for row in logs:
        for key in ("loss", "learning_rate", "grad_norm"):
            if key in row:
                check(math.isfinite(float(row[key])) and float(row[key]) >= 0, "invalid training metric")
    return {
        "epoch": epoch,
        "step": step,
        "logged_updates": len(logs),
        "last_logged_step": steps[-1],
        "first_loss": float(logs[0]["loss"]),
        "last_loss": float(logs[-1]["loss"]),
        "state_sha256": digest(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("epoch", "step"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    state = trainer_state(args.checkpoint, args.epoch, args.step)
    base = scan(args.base, args.workers)
    trained = scan(args.checkpoint, args.workers)
    result = compare(base, trained)
    check(state == trainer_state(args.checkpoint, args.epoch, args.step), "trainer state changed")
    write(
        args.output,
        dict(
            **state,
            **result,
            base=base["files"],
            files=trained["files"],
            model_bytes=trained["model_bytes"],
        ),
    )


if __name__ == "__main__":
    main()
