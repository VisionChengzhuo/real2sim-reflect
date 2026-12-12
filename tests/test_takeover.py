from types import SimpleNamespace

import pytest

from real2sim_reflect import takeover as t
from real2sim_reflect.io import digest, read, write


def h(n):
    return f"{n:064x}"


def observation(i):
    return dict(
        suite="libero_10",
        task_id=0,
        trial_id=i,
        id=f"scene-{i}",
        shard=0,
        initial_sha=h(10 * i),
        reset_sha=h(10 * i + 1),
        first_frame=[h(10 * i + 2), h(10 * i + 3)],
    )


def baseline():
    row = observation(2)
    return dict(regular={row["id"]: dict(row, case=row["id"])}, dynamic={}, plus={})


@pytest.mark.parametrize(
    "update",
    [
        {"initial_sha": h(21)},
        {"reset_sha": h(20)},
        {"first_frame": observation(2)["first_frame"]},
        {"id": "scene-2"},
        {"initial_sha": h(999)},
        {"reset_sha": h(31)},
        {"trial_id": 3},
        {"shard": -1},
        {"first_frame": [h(1)]},
    ],
)
def test_pool_separation(update):
    t.check_pool([observation(1), observation(3)], {h(999)}, baseline())
    with pytest.raises(ValueError):
        t.check_pool([dict(observation(1), **update), observation(3)], {h(999)}, baseline())


def receipt(tmp_path):
    paths = SimpleNamespace(
        baseline=tmp_path,
        checkpoint=tmp_path / "ck",
        receipt=tmp_path / "receipt",
        roster=tmp_path / "roster",
        protected=tmp_path / "protected",
    )
    write(
        paths.checkpoint,
        dict(step=14, epoch=1, updated_text=2, updated_merger=3, frozen_vision=4, files={"weights": h(5)}),
    )
    write(paths.baseline / "scores.json", dict(models=["a", "b"], steps=[14, 12]))
    write(paths.roster, observation(1))
    write(paths.protected, {"sha256": h(999)})
    proof = dict(
        model="a",
        step=14,
        panel="pool",
        preflight=False,
        roster_sha=digest(paths.roster),
        protected_sha=digest(paths.protected),
        scores_sha=digest(paths.baseline / "scores.json"),
        checkpoint_sha=digest(paths.checkpoint),
        results={"scene-1": h(63)},
    )
    write(paths.receipt, proof)
    paths.receipt_sha = digest(paths.receipt)
    return paths, proof


def test_receipt_and_gate(tmp_path, monkeypatch):
    paths, proof = receipt(tmp_path)

    def reject(*_):
        raise ValueError("SFT1 gate")

    monkeypatch.setattr(t, "stage_one", reject)
    with pytest.raises(ValueError, match="SFT1 gate"):
        t.authorize(paths)
    monkeypatch.setattr(t, "stage_one", lambda folder, model: ({}, baseline()))
    assert t.authorize(paths) == (proof, [observation(1)])
    assert t.fingerprint(proof) == paths.receipt_sha
    paths.checkpoint.write_text("{}")
    with pytest.raises(ValueError, match="changed checkpoint_sha"):
        t.authorize(paths)


@pytest.mark.parametrize(
    "changes",
    [
        dict(step=13),
        dict(model="b"),
        dict(preflight=True),
        dict(panel="regular"),
        dict(results={}),
        dict(roster_sha=h(1)),
        dict(scores_sha=h(1)),
        dict(protected_sha=h(1)),
    ],
)
def test_wrong_run_is_rejected(tmp_path, monkeypatch, changes):
    paths, proof = receipt(tmp_path)
    monkeypatch.setattr(t, "stage_one", lambda folder, model: ({}, baseline()))
    paths.receipt = tmp_path / "other"
    write(paths.receipt, dict(proof, **changes))
    paths.receipt_sha = digest(paths.receipt)
    with pytest.raises(ValueError):
        t.authorize(paths)


def test_all_rollouts_accounted_for_without_training(tmp_path):
    paths, proof = receipt(tmp_path)
    part = tmp_path / "part0"
    counts = {k: 1 for k in t.TOTALS}
    counts["overflow"] = 0
    write(
        part / "roster.json",
        dict(panel="pool", model="a", preflight=False, ids=["scene-1"], roster_sha=proof["roster_sha"]),
    )
    write(part / "scene-1" / "result.json", {})
    write(part / "summary.json", dict(panel="pool", model="a", preflight=False, n=1, **counts))
    assert list(t.jobs(tmp_path, proof, [observation(1)])) == [
        (part / "scene-1", observation(1), "a", h(63))
    ]
    results = [dict(status="student_success", shard=0, case="scene-1", result_sha=h(63), counts=counts)]
    report = t.finish(tmp_path, tmp_path / "out", paths.receipt_sha, proof, results)
    assert report == read(tmp_path / "out" / "summary.json")
    assert report["takeovers"] == report["training_rows"] == 0
    assert (tmp_path / "out" / "indices.jsonl").read_bytes() == b""
    with pytest.raises(ValueError, match="incomplete"):
        t.finish(tmp_path, tmp_path / "other", paths.receipt_sha, proof, [])
    results[0]["status"] = "takeover"
    with pytest.raises(ValueError, match="successful source"):
        t.finish(tmp_path, tmp_path / "invalid", paths.receipt_sha, proof, results)
    write(part / "extra" / "result.json", {})
    with pytest.raises(ValueError, match="extra"):
        list(t.jobs(tmp_path, proof, [observation(1)]))
