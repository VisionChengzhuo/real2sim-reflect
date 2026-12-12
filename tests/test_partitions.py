import pytest

from real2sim_reflect.io import digest, write
from real2sim_reflect.partitions import verify_scenes


def pool(tmp_path):
    row = {"start": "1" * 64, "reset": "2" * 64, "success": True}
    for i, panel in enumerate(("regular", "plus", "dynamic"), 3):
        write(tmp_path / (panel + ".jsonl"), dict(initial_sha=str(i) * 64, reset_sha=str(i + 3) * 64))
    path = tmp_path / "reserved.jsonl"
    write(path, dict(initial_sha="a" * 64, reset_sha="b" * 64))
    return row, path


def test_binds_reserved_and_eval_rosters(tmp_path):
    row, p = pool(tmp_path)
    h = digest(p)
    report = verify_scenes([row], tmp_path, [(p, h)])
    assert report["reserved"] == [dict(sha256=h, rows=1)]
    assert report["checked_states"] == 2 and report["excluded_states"] == 8 and report["overlap"] == 0
    assert report["panels"]["dynamic"]["sha256"] == digest(tmp_path / "dynamic.jsonl")
    p.write_text(p.read_text() + " ")
    with pytest.raises(ValueError, match="changed reserved"):
        verify_scenes([row], tmp_path, [(p, h)])


@pytest.mark.parametrize("field", ["start", "reset"])
@pytest.mark.parametrize("value", ["3", "4", "5", "6", "7", "8", "a", "b"])
def test_no_cross_partition_leaks(tmp_path, field, value):
    row, p = pool(tmp_path)
    row[field] = value * 64
    with pytest.raises(ValueError, match="reserved scene"):
        verify_scenes([row], tmp_path, [(p, digest(p))])


def test_no_cross_field_duplicates_or_diagnostic_rows(tmp_path):
    row, p = pool(tmp_path)
    same = dict(row, reset=row["start"])
    assert verify_scenes([same], tmp_path)["checked_states"] == 1
    with pytest.raises(ValueError, match="repeated"):
        verify_scenes([row, dict(row, start=row["reset"], reset="f" * 64)], tmp_path)
    for bad in [dict(row, success=False), dict(row, diagnostic_only=True), dict(row, reset="x")]:
        with pytest.raises(ValueError):
            verify_scenes([bad], tmp_path)
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="empty exclusion"):
        verify_scenes([row], tmp_path, [(p, digest(p))])
