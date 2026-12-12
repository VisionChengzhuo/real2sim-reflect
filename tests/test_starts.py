import pytest

from real2sim_reflect.report import SUITES
from real2sim_reflect.starts import choose


def test_starts_are_disjoint_from_development_and_balanced():
    rows = [
        dict(
            suite=s, task_id=t, trial_id=i, initial_sha=f"{s}-{t}-{i}", id=f"{s}-{t}-{i}", private="remove"
        )
        for s in sorted(SUITES)
        for t in range(10)
        for i in range(6)
    ]
    selected, dev = choose(rows, {"reserved"}, 4, 8)
    assert len(selected) == 160 and len(dev) == 40
    assert all(r["trial_id"] != 0 and "private" not in r for r in selected)
    assert choose(rows[::-1], {"reserved"}, 4, 8)[0] == selected
    assert all(sum(r["shard"] == j for r in selected) == 20 for j in range(8))
    with pytest.raises(ValueError, match="insufficient"):
        choose(rows, set(), 6, 8)
    with pytest.raises(ValueError, match="reserved"):
        choose(rows, {rows[3]["initial_sha"]}, 4, 8)
