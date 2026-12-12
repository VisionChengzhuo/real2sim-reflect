import hashlib
from copy import deepcopy

import pytest

from real2sim_reflect import throughput as t
from real2sim_reflect.io import digest, encoded, read, write


def test_busy_seconds_and_tail():
    assert t.occupancy([(3, 8), (6, 9), (9, 10)], 1, 12) == {0: 4, 1: 5, 2: 2}
    with pytest.raises(ValueError, match="outside"):
        t.occupancy([(2, 3)], 2, 2.5)
    assert t.distribution(range(1, 101)) == {
        "count": 100,
        "mean": 50.5,
        "p50": 50,
        "p90": 90,
        "p95": 95,
        "p99": 99,
    }
    with pytest.raises(ValueError, match="bad measurement"):
        t.distribution([1, float("nan")])


def folder_case(folder, model, panel, start, rejected):
    request = dict(
        body_sha="f" * 64, generated=0 if rejected else 10, request_begin=start, request_end=start + 2
    )
    step = dict(request, latency=2, overflow=rejected, valid=not rejected)
    write(folder / "trace.json", dict(steps=[step]))
    write(folder / "requests.jsonl", request)
    result = dict(
        model=model,
        panel=panel,
        case="a",
        preflight=False,
        success=False,
        trace_sha=digest(folder / "trace.json"),
        decisions=1,
        valid=int(not rejected),
        overflow=int(rejected),
        generated=request["generated"],
        wall=3,
    )
    write(folder / "result.json", result)
    return dict(result, inference_wall=2, result_sha=digest(folder / "result.json"))


@pytest.mark.parametrize("generated", [0, 8])
def test_overflow_is_still_measured(tmp_path, generated):
    c = folder_case(tmp_path, "m", "regular", 1, True)
    trace = tmp_path / "trace.json"
    ledger = tmp_path / "requests.jsonl"

    def change(path, value):
        item = read(path)
        if path == trace:
            item["steps"][0]["generated"] = value
        else:
            item["generated"] = value
        path.write_text(encoded(item) + "\n")

    change(trace, generated)
    change(ledger, generated)
    c.update(trace_sha=digest(trace), generated=generated)
    assert t.episode(tmp_path, c) == [(1, 3)]
    change(ledger, generated + 1)
    with pytest.raises(ValueError, match="request changed"):
        t.episode(tmp_path, c)
    ledger.write_text("")
    with pytest.raises(ValueError, match="incomplete request"):
        t.episode(tmp_path, c)
    ledger.unlink()
    with pytest.raises(FileNotFoundError):
        t.episode(tmp_path, c)


def test_profile_verifies_evidence_and_charges_idle(tmp_path, monkeypatch):
    root, rosters, report = [tmp_path / name for name in ("run", "rosters", "report")]
    models = ["first", "second"]
    scores = dict(models=models, steps=[2, 4], results={m: {} for m in models})
    data = {m: {} for m in models}
    for panel in t.PANELS:
        monkeypatch.setitem(t.SIZES, panel, 1)
        frozen = rosters / (panel + ".jsonl")
        write(frozen, dict(id="a", shard=0))
        for i, m in enumerate(models):
            folder = root / panel / m / "part0" / "a"
            data[m][panel] = {"a": folder_case(folder, m, panel, 10 + i, i == 1)}
            scores["results"][m][panel] = dict(roster_sha=digest(frozen), success=0)
    write(report / "cases.json", data)
    scores["case_payload_sha256"] = hashlib.sha256(encoded(data).encode()).hexdigest()
    write(report / "scores.json", scores)
    pin = digest(report / "scores.json")

    def run():
        return t.profile(root, rosters, report, pin)

    for q in run()["panels"].values():
        assert q["elapsed_s"] == 3 and q["gpus"] == 2 and q["cases"] == 2
        assert q["protocol_valid"] == q["protocol_valid_failures"] == q["invalid"] == 1
        assert q["overflows"] == q["overflow_cases"] == 1
        assert q["valid_per_gpu_hour"] == 600
        assert q["generated_tokens"] == 10
        assert q["mean_inflight_per_lane"] == q["http_share_of_case_time"] == 2 / 3
        assert q["no_request_fraction"] == 1 / 3
    with pytest.raises(ValueError, match="untrusted report"):
        t.profile(root, rosters, report, "3" * 64)
    extra = folder.parent / "extra" / "requests.jsonl"
    write(extra, dict(unexpected=True))
    with pytest.raises(ValueError, match="unexpected"):
        run()
    extra.unlink()
    for name in ("result.json", "trace.json"):
        path = folder / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="changed"):
            run()
        path.write_bytes(original)
    invalid = deepcopy(data)
    invalid["first"]["regular"]["a"]["success"] = True
    (report / "cases.json").write_text(encoded(invalid))
    with pytest.raises(ValueError, match="case digest"):
        run()


@pytest.mark.parametrize(
    "field,value,problem",
    [
        ("preflight", True, "mock"),
        ("wall", 1, "case wall"),
        ("inference_wall", 1, "case timing"),
        ("valid", 0, "valid mismatch"),
    ],
)
def test_episode_rejects_inconsistency(tmp_path, field, value, problem):
    case = folder_case(tmp_path, "first", "regular", 10, False)
    case[field] = value
    with pytest.raises(ValueError, match=problem):
        t.episode(tmp_path, case)
