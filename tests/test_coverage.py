import hashlib
import json
import sys
from copy import deepcopy

import pytest

from real2sim_reflect.coverage import load_run, main, repeated_regular
from real2sim_reflect.report import SUITES


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def cases(name):
    out = {}
    for suite in sorted(SUITES):
        for task in range(10):
            for i in range(2):
                case = f"{suite}-{task:02d}-{i}"
                result = i == 0
                out[case] = dict(
                    case=case,
                    panel="regular",
                    model="policy",
                    preflight=False,
                    suite=suite,
                    task_id=task,
                    seed=0,
                    sim_seed=7,
                    initial_sha=sha("initial" + case),
                    reset_sha=sha("reset" + case),
                    first_frame=[sha("left" + case), sha("right" + case)],
                    result_sha=sha(name + case),
                    decisions=4,
                    valid=4,
                    json_valid=4,
                    termination="done",
                    success=result,
                    budgets=[dict(decisions=4, success=result) for _ in range(4)],
                )
    return out


def flip(row):
    row["success"] = not row["success"]
    for b in row["budgets"]:
        b["success"] = row["success"]


def test_scene_changes_do_not_always_change_task_coverage():
    a, b, c = [cases(n) for n in "abc"]
    for key in ["libero_goal-00-0", "libero_goal-00-1", "libero_goal-01-0"]:
        flip(b[key])
    for panel in [a, b, c]:
        flip(panel["libero_goal-02-0"])
    summary = repeated_regular([a, dict(reversed(list(b.items()))), c])
    assert summary["cases"] == dict(never=40, always=37, variable=3)
    assert summary["by_suite"]["libero_goal"] == dict(
        always_covered=8, never_covered=1, variable=1, successes=[9, 8, 9]
    )
    assert summary["never_covered"] == ["libero_goal-02"]
    assert [gate["zero_tasks"] for gate in summary["gates"]] == [1, 2, 1]
    assert "libero_goal-00" in summary["always_covered"]
    assert sum(summary["failure_reasons"].values()) == 124


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 1),
        ("sim_seed", 2),
        ("initial_sha", sha("other")),
        ("task_id", 11),
        ("panel", "dynamic"),
        ("first_frame", [sha("other"), sha("second")]),
        ("first_frame", []),
        ("preflight", True),
        ("result_sha", "no"),
        ("json_valid", 5),
        ("decisions", False),
        ("termination", "decision_limit"),
        ("success", 1),
        ("reset_sha", sha("x")),
        ("budgets", []),
    ],
)
def test_bad_evidence(field, value):
    a = cases("first")
    b = cases("second")
    b["libero_10-00-0"][field] = value
    with pytest.raises(ValueError):
        repeated_regular([a, b])


def test_empty_missing_and_reused():
    a, b = cases("a"), cases("b")
    with pytest.raises(ValueError):
        repeated_regular([a])
    with pytest.raises(ValueError, match="reused"):
        repeated_regular([a, deepcopy(a)])
    b.pop("libero_10-03-1")
    with pytest.raises(ValueError, match="unpaired"):
        repeated_regular([a, b])


def test_cli(tmp_path, monkeypatch):
    argv = ["coverage"]
    for k in ("first", "next"):
        path = tmp_path / k
        rows = cases(k)
        path.write_text(json.dumps({"policy": {"regular": rows} if k == "first" else rows}))
        digest = sha(path.read_text())
        with pytest.raises(ValueError, match="file changed"):
            load_run(path, sha("unrelated"), "policy")
        argv += ["--run", str(path), digest, "policy", sha("checkpoint")]
    output = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [*argv[:-1], sha("wrong"), "--output", str(output)])
    with pytest.raises(ValueError, match="different checkpoint"):
        main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output)])
    main()
    result = json.loads(output.read_bytes())
    assert result["regular"]["repeats"] == 2
    assert result["regular"]["cases"]["variable"] == 0
    assert "eligible" not in result["regular"]
    with pytest.raises(FileExistsError):
        main()
