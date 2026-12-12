"""Prepare PEAR EpisodeDataset files from a frozen set of eligible training starts."""

import argparse
from collections import defaultdict
from pathlib import Path

from .io import check, digest, read, roster, write
from .report import SUITES


def split(rows, protected):
    tasks = defaultdict(list)
    seen = set()
    for row in rows:
        suite, task, trial = row["suite"], row["task_id"], row["trial_id"]
        sha = row["initial_sha"]
        key = (suite, task, trial)
        check(suite in SUITES and task in range(10) and trial in range(50), "bad scene ID")
        check(sha not in protected and sha not in seen and key not in seen, "duplicate or reserved scene")
        seen.update((key, sha))
        tasks[(suite, task)].append((sha, trial))
    check(
        len(tasks) == 40 and all(len(items) > 1 for items in tasks.values()),
        "insufficient training coverage",
    )
    training, validation = [], []
    for (suite, task), items in sorted(tasks.items()):
        trials = [trial for _, trial in sorted(items)]
        training.append(dict(suite=[suite], task_id=[task], trial_id=trials[1:]))
        validation.append(dict(suite=[suite], task_id=[task], trial_id=trials[:1]))
    return training, validation


def verify(directory, expected):
    index = directory / "index.json"
    check(digest(index) == expected, "changed episode index")
    receipt = read(index)
    for name in ("train", "development"):
        check(digest(directory / f"{name}.json") == receipt[name], "changed episodes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "protected", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--roster-sha", required=True)
    parser.add_argument("--protected-sha", required=True)
    args = parser.parse_args()
    check(
        digest(args.roster) == args.roster_sha and digest(args.protected) == args.protected_sha,
        "input drift",
    )
    from .export import read_jsonl

    reserved = {row["sha256"] for row in read_jsonl(args.protected)}
    check(reserved, "empty exclusion manifest")
    rows = roster(args.roster)
    train, dev = split(rows, reserved)
    args.output.mkdir(parents=True, exist_ok=False)
    index = dict(
        training=len(rows) - len(dev),
        validation=len(dev),
        source=args.roster_sha,
        protected=args.protected_sha,
    )
    for name, products in (("train", train), ("development", dev)):
        f = args.output / f"{name}.json"
        write(f, dict(env_class="pear.envs.libero.env.LiberoEnv", data_source="suite", env=products))
        index[name] = digest(f)
    write(args.output / "index.json", index)
    print("Prepared episodes", index["training"], index["validation"], digest(args.output / "index.json"))


if __name__ == "__main__":
    main()
