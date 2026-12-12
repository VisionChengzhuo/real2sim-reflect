"""Benchmark a preapproved local SGLang server on immutable training-domain requests."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from threading import Barrier

from .io import check, digest, encoded, read, write
from .protocol import PROMPT, parse


def signature(obj):
    return hashlib.sha256(encoded(obj).encode()).hexdigest()


def inputs(path, expected):
    check(digest(path) == expected, "replay manifest changed")
    manifest = read(path)
    check(manifest["name"] == "train-only", "only train-domain examples can be used")
    requests = manifest["requests"]
    check([r["id"] for r in requests] == list(range(32)), "warmup and three eight-request rounds required")
    check(len({r["sha256"] for r in requests}) == len(requests), "repeated request")
    payloads = []
    for row in requests:
        src = Path(row["path"])
        check(src.resolve().parent == path.resolve().parent and not src.is_symlink(), "untrusted request")
        data = src.read_bytes()
        check(hashlib.sha256(data).hexdigest() == row["sha256"], "changed request")
        obj = json.loads(data)
        check(encoded(obj).encode() == data, "non-canonical payload")
        system, user = obj["messages"]
        check(system == {"role": "system", "content": PROMPT} and user["role"] == "user", "prompt drift")
        check(
            obj
            == dict(
                model=manifest["model"],
                messages=[system, user],
                temperature=0.0,
                top_p=1.0,
                seed=0,
                stream=False,
                max_tokens=256,
                chat_template_kwargs={"enable_thinking": False},
            ),
            "changed generation parameters",
        )
        pictures = [q["image_url"]["url"] for q in user["content"] if q["type"] == "image_url"]
        check(len(pictures) == row["frames"] and row["frames"] in (2, 4), "invalid view count")
        check(all(url.startswith("data:image/png;base64,") for url in pictures), "non-inline camera")
        # Ask the server to report actual token IDs for exact A/B comparison.
        payloads.append(encoded(dict(obj, return_token_ids=True)).encode())
    return manifest["model"], payloads


def summarize(reply, model):
    check(reply["model"] == model and len(reply["choices"]) == 1, "wrong response")
    choice = reply["choices"][0]
    raw = choice["message"]["content"]
    usage = reply["usage"]
    tokens = choice["response_token_ids"]
    prompt = choice["prompt_token_ids"]
    check(0 < len(tokens) == usage["completion_tokens"] <= 256, "incomplete response tokens")
    check(0 < len(prompt) == usage["prompt_tokens"] < 12000, "prompt token count")
    check(all(type(v) is int for v in tokens + prompt), "invalid token ids")
    check(
        isinstance(raw, str)
        and not choice["message"].get("reasoning_content")
        and not choice["message"].get("reasoning"),
        "unexpected reasoning",
    )
    try:
        action = parse(raw)
        valid = choice["finish_reason"] == "stop"
    except (ValueError, KeyError, TypeError, OverflowError):
        valid = False
        action = None
    return dict(
        raw_sha=signature(raw),
        action_sha=signature(action),
        valid=valid,
        finish=choice["finish_reason"],
        output_sha=signature(tokens),
        input_sha=signature(prompt),
        prompt=len(prompt),
        generated=len(tokens),
    )


def send(job):
    index, payload, model, port, barrier = job
    connection = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        barrier.wait(timeout=30)
        begin = time.monotonic()
        connection.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        response = connection.getresponse()
        check(response.status == 200, "inference request failed")
        data = response.read()
        end = time.monotonic()
    finally:
        connection.close()
    return dict(
        id=index,
        body_sha=hashlib.sha256(payload).hexdigest(),
        request_begin=begin,
        request_end=end,
        **summarize(json.loads(data), model),
    )


def run(manifest, pin, port):
    model, payloads = inputs(manifest, pin)
    records = []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(payloads), 8):
            barrier = Barrier(8)
            jobs = [(i, payloads[i], model, port, barrier) for i in range(start, start + 8)]
            results = list(pool.map(send, jobs))
            records.extend(results)
    return dict(model=model, manifest=pin, records=records)


def measurements(ledger):
    rows = ledger["records"]
    check([r["id"] for r in rows] == list(range(32)), "incomplete ledger")
    check(len({r["body_sha"] for r in rows}) == len(rows), "duplicate body")
    durations = []
    last = 0
    for offset in range(0, 32, 8):
        group = rows[offset : offset + 8]
        check(
            all(
                math.isfinite(r["request_begin"])
                and math.isfinite(r["request_end"])
                and last < r["request_begin"] < r["request_end"]
                and r["generated"] > 0
                for r in group
            ),
            "invalid window",
        )
        last = max(r["request_end"] for r in group)
        if offset:
            durations.append(last - min(r["request_begin"] for r in group))
    seconds = sum(durations)
    latencies = sorted(r["request_end"] - r["request_begin"] for r in rows[8:])
    return dict(
        durations=durations,
        seconds=seconds,
        requests_per_second=24 / seconds,
        output_tokens_per_second=sum(r["generated"] for r in rows[8:]) / seconds,
        median_latency=statistics.median(latencies),
        p95_latency=latencies[math.ceil(0.95 * 24) - 1],
        valid=sum(r["valid"] for r in rows),
    )


def compare(reference, candidate):
    check(all(reference[k] == candidate[k] for k in ("model", "manifest")), "different model or inputs")
    base, trial = map(measurements, (reference, candidate))
    mismatches = []
    for left, right in zip(reference["records"], candidate["records"], strict=True):
        check(all(left[k] == right[k] for k in ("id", "body_sha")), "different request bytes")
        fields = [
            k
            for k in (
                "prompt",
                "input_sha",
                "output_sha",
                "generated",
                "finish",
                "valid",
                "raw_sha",
                "action_sha",
            )
            if left[k] != right[k]
        ]
        if fields:
            mismatches.append(dict(id=left["id"], fields=fields))
    ratios = [a / b for a, b in zip(base["durations"], trial["durations"], strict=True)]
    return dict(
        baseline=base,
        candidate=trial,
        speedup=base["seconds"] / trial["seconds"],
        round_speedups=ratios,
        mismatches=mismatches,
        replay_pass=not mismatches and base["valid"] == 32 and min(ratios) > 1,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    check(not os.getenv("CUDA_VISIBLE_DEVICES"), "CPU client required")
    if args.verify_only:
        check(args.port is None and args.output is None, "verification opens no service")
        model, bodies = inputs(args.manifest, args.sha)
        print("VALID", model, len(bodies), signature([hashlib.sha256(b).hexdigest() for b in bodies]))
        return
    check(
        args.port is not None and 0 < args.port < 65536 and args.output is not None,
        "local port and output required",
    )
    check(
        not args.output.exists() and not args.output.resolve().is_relative_to("/dev/shm"),
        "new disk output required",
    )
    ledger = run(args.manifest, args.sha, args.port)
    stats = measurements(ledger)
    write(args.output, ledger)
    print("REPLAY", stats["valid"], stats["seconds"], digest(args.output), flush=True)


if __name__ == "__main__":
    main()
