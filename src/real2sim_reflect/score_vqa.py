"""Audit the original EvalScope files. Join on case identity, never completion order."""

import base64
import hashlib
import json
from collections import Counter
from pathlib import Path

from .benchmarks import NAME, VOCAB
from .io import check, digest, read, roster


def indexed(path, key):
    records = {}
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            uid = key(item)
            check(uid not in records, "duplicate EvalScope response")
            records[uid] = item
    return records


def score_vqa(root, frozen, model):
    inputs = roster(frozen)
    hashes = {}
    cases = {}
    for shard in sorted({r["shard"] for r in inputs}):
        subset = [r for r in inputs if r["shard"] == shard]
        ids = [r["id"] for r in subset]
        part = root / model / f"part{shard}"
        run = read(part / "run.json")
        check(
            run == dict(model=model, preflight=False, n=len(ids), roster_sha=digest(frozen), ids=ids),
            "incomplete or mock VQA run",
        )
        data = part / "evalscope"
        raw = data / "predictions" / model / f"{NAME}_default.jsonl"
        review = data / "reviews" / model / f"{NAME}_default.jsonl"
        report = data / "reports" / model / f"{NAME}.json"
        pred = indexed(raw, lambda x: x["metadata"]["case"])
        judged = indexed(review, lambda x: x["sample_score"]["sample_metadata"]["case"])
        check(pred.keys() == judged.keys() == set(ids), "EvalScope ID mismatch")
        hashes[str(shard)] = [digest(f) for f in (raw, review, report)]
        totals = Counter()
        for row in subset:
            uid = row["id"]
            p, j = pred[uid], judged[uid]
            model_output = p["model_output"]
            check(model_output["model"] == model and not model_output.get("error"), "wrong model or error")
            check(p["index"] == j["index"] and len(model_output["choices"]) == 1, "response pairing")
            choice = model_output["choices"][0]
            check(choice["stop_reason"] == "stop", "unfinished response")
            answer = choice["message"]["content"]
            system, question, target = [msg["content"] for msg in row["messages"]]
            check(target in VOCAB and j["target"] == [target], "VQA target")
            actual_system, actual_user, actual_reply = p["messages"]
            check(
                [msg["role"] for msg in p["messages"]] == ["system", "user", "assistant"]
                and actual_reply["content"] == answer,
                "message sequence",
            )
            image, text = actual_user["content"]
            url = image["image"]
            check(url.startswith("data:image/png;base64,"), "unrecognized VQA image")
            binary = base64.b64decode(url.split(",", 1)[1], validate=True)
            check(hashlib.sha256(binary).hexdigest() == digest(Path(row["images"][0])), "wrong image")
            check(
                actual_system["content"] == system and text["text"] == question.removeprefix("<image>"),
                "prompt drift",
            )
            item = j["sample_score"]["score"]
            check(item["status"] == "success" and item["prediction"] == answer, "review drift")
            valid = answer.strip() in VOCAB
            hit = valid and answer.strip() == target
            values = {"exact_match": int(hit), "short_answer": int(valid)}
            check(item["value"] == values, "review disagrees with exact match")
            totals.update(values)
            usage = model_output["usage"]
            cases[uid] = dict(
                success=hit, valid=valid, generated=usage["output_tokens"], prompt=usage["input_tokens"]
            )
        record = read(report)
        check(record["num"] == len(ids) and record["model_name"] == model, "report header")
        metrics = {metric["identity"]["name"]: metric for metric in record["metrics"]}
        check(totals.keys() == metrics.keys(), "missing metric")
        for name, count in totals.items():
            entry = metrics[name]
            check(
                entry["num"] == len(ids) and abs(entry["score"] - count / len(ids)) <= 0.000051,
                "report score",
            )
    check(len(cases) == len(inputs), "missing answers")
    return dict(
        n=len(cases),
        correct=sum(r["success"] for r in cases.values()),
        valid=sum(r["valid"] for r in cases.values()),
        generated=sum(r["generated"] for r in cases.values()),
        prompt=sum(r["prompt"] for r in cases.values()),
        roster_sha=digest(frozen),
        evalscope_sha=hashes,
    ), cases
