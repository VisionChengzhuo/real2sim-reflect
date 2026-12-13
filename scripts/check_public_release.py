#!/usr/bin/env python3
"""Inspect Git blobs before publishing the staged changes or outgoing commits."""

import argparse
import ipaddress
import re
import subprocess
import unicodedata
from pathlib import Path

MAX_BYTES = 256 * 1024
RULES = {
    "credential format": (
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[\w]{20,}"
        r"|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|AIza[\w-]{35}|(?:AKIA|ASIA)[0-9A-Z]{16}"
        r"|xox[baprs]-[\w-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b"
    ),
    "credential literal": (
        r"""\b(?:[\w-]*(?:api[_-]?key|secret|password|access[_-]?token|auth[_-]?token)|token)\b"""
        r"""["']?\s*[:=]\s*["'](?![<{$.])[^"'\s]{5,}["']"""
        r"|\bBearer\s+[\w./+\-=]{16,}|://[^/@\s:]+:[^/@\s]+@"
    ),
    "private path": (r"/(?:m2v[_]intern|ytech[_]m2v[^/\s]*|home/[a-z][a-z0-9_-]*|pfs)(?=/|\b)"),
    "private host": (
        r"\b(?:[a-z0-9-]+\.)+(?:corp\.[a-z0-9.-]+|txyun|internal|intranet|local|lan)(?![.\w-])"
        r"|\b(?:rack-[a-z0-9-]+|tcz-cpu-[a-z0-9-]+|[k]ml-dev|ambition-(?:vps|mac))\b"
    ),
    "personal contact": (
        r"\b[\w.+-]+@(?!users\.noreply\.github\.com\b)[\w.-]+\.[a-z]{2,}\b"
        r"|(?<!\d)\+86[ -]?1[3-9]\d{9}(?!\d)"
    ),
}
COMPILED_RULES = {name: re.compile(pattern, re.I) for name, pattern in RULES.items()}
PRIVATE_FIELDS = re.compile(
    r"(?:measured|qualitative)[\W_]*scene[\W_]*evidence|(?:teacher|grounding)[\W_]*"
    r"(?:evidence|hint|measurement|prompt|reply|raw|observation)|ground[\W_]*truth"
    r"|\b(?:qpos|qvel|offset_cm|gripper_width_cm|object_to_destination_cm)\b|量得|量测真值",
    re.I,
)
IP_LITERALS = re.compile(
    r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])|"
    r"(?<![\w:])(?:fc[0-9a-f]{2}|fd[0-9a-f]{2}|fe[89ab][0-9a-f]):[0-9a-f:]+",
    re.I,
)


def git(*args):
    result = subprocess.run(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if result.returncode:
        raise SystemExit(f"Git could not complete {args[0]} for the release check")
    return result.stdout


def files(*args):
    return git(*args).decode().rstrip("\0").split("\0")


def findings(data, *, sample=False):
    if len(data) > MAX_BYTES:
        return ["oversized file"]
    if b"\0" in data:
        return ["binary file"]
    try:
        source = unicodedata.normalize("NFKC", data.decode())
    except UnicodeDecodeError:
        return ["non-UTF-8 file"]
    source = "".join(char for char in source if unicodedata.category(char) != "Cf")
    problems = [name for name, pattern in COMPILED_RULES.items() if pattern.search(source)]
    for match in IP_LITERALS.finditer(source):
        try:
            address = ipaddress.ip_address(match[0])
        except ValueError:
            continue
        if (address.is_private or address.is_link_local) and not (
            address.is_loopback or address.is_unspecified
        ):
            problems.append("private IP")
            break
    if sample and PRIVATE_FIELDS.search(source):
        problems.append("teacher-only field or text")
    return problems


def scan_file(ref, name):
    if findings(name.encode(), sample=True):
        return [("<redacted path>", "sensitive filename")]
    if Path(name).suffix in {".pem", ".key", ".p12", ".safetensors"}:
        return [(name, "restricted file type")]
    entry = (
        git("ls-files", "--stage", "-z", "--", name) if not ref else git("ls-tree", "-z", ref, "--", name)
    )
    if not entry.startswith((b"100644 ", b"100755 ")):
        return [(name, "non-regular file")]
    blob = f"{ref}:{name}"
    data = git("show", blob)
    return [(name, match) for match in findings(data, sample=name.startswith("examples/trajectories/"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--base", help="last public commit, exclusive")
    args = parser.parse_args()
    problems = []
    checked = 0
    commits = []
    if args.staged:
        versions = [("", files("diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z"))]
    else:
        base = git("rev-parse", "--verify", "--end-of-options", args.base + "^{commit}").decode().strip()
        git("merge-base", "--is-ancestor", base, "HEAD")
        commits = git("rev-list", base + "..HEAD").decode().splitlines()
        versions = [
            (
                commit,
                files(
                    "diff-tree",
                    "--root",
                    "-m",
                    "--no-commit-id",
                    "-r",
                    "--name-only",
                    "--diff-filter=ACMRT",
                    "-z",
                    commit,
                ),
            )
            for commit in commits
        ]
        for commit in commits:
            metadata = git("show", "-s", "--format=%an%n%ae%n%cn%n%ce%n%B", commit)
            problems.extend((f"commit {commit[:12]}", rule) for rule in findings(metadata, sample=True))
    for ref, names in versions:
        for name in sorted(set(names) - {""}):
            checked += 1
            problems.extend(scan_file(ref, name))
    for location, rule in problems:
        print(f"FAIL {location} [{rule}]")
    print(f"Checked {checked} file versions and {len(commits)} outgoing commits; {len(problems)} findings")
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())
