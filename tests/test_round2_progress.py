"""Regression tests for Round-2 progress examples, bilingual gates, §6.4 audit and paired gate."""

from copy import deepcopy
from pathlib import Path

import pytest

from real2sim_reflect.active_context import preview
from real2sim_reflect.flywheel_gate import reflection_parts, reject_gripper_aperture
from real2sim_reflect.io import read
from real2sim_reflect.paired_gate import (
    compare_panel,
    evaluate_panels,
    load_panel_cases,
)
from real2sim_reflect.paired_gate import (
    main as paired_main,
)
from real2sim_reflect.protocol import ARM
from real2sim_reflect.recovery import assess_critical_states, directions
from real2sim_reflect.recovery_trace import trace

ROOT = Path(__file__).resolve().parents[1] / "examples/trajectories/sft2/round2-progress-20261215"


def make_action(**kwargs):
    return {
        "arm": {k: float(kwargs.get(k, 0.0)) for k in ARM},
        "gripper": {"width": float(kwargs.get("width", 0.0))},
    }


@pytest.mark.parametrize(
    ("text", "move", "ok"),
    [
        ("夹爪偏后偏左且已闭合。立即前移、右移、张开夹爪。", make_action(x=5.0, y=-3.0, width=7.5), True),
        ("夹爪抵住柜沿且偏航角偏小。立即抬升、正向偏航。", make_action(z=6.0, yaw=0.5), True),
        ("夹爪偏后。立即前移。", make_action(x=-5.0), False),
        ("夹爪偏高。立即下放。", make_action(z=-4.0, y=2.0), False),
        ("夹爪偏右。立即左移。", make_action(y=4.0, yaw=0.1), True),
        ("夹爪偏右。立即左移。", make_action(y=4.0, yaw=0.3), False),
        ("Move forward and open.", make_action(x=3.0, width=4.0), True),
    ],
)
def test_bilingual_directions(text, move, ok):
    assert directions(text, move) is ok


def test_two_state_gripper_aperture_strictness():
    # Backward-compatible default still accepts 半开.
    reject_gripper_aperture("夹爪半开且偏左")
    reflection_parts("夹爪半开未夹住碗沿。立即闭合夹爪。")

    # Strict two-state mode enforces {已闭合, 全开} only.
    reject_gripper_aperture("夹爪已闭合且偏左", allow_half_open=False)
    reject_gripper_aperture("夹爪全开但偏后", allow_half_open=False)
    reflection_parts("夹爪全开且相对黑碗偏后。立即前移。", allow_half_open=False)
    with pytest.raises(ValueError, match="已闭合、全开"):
        reject_gripper_aperture("夹爪半开且偏左", allow_half_open=False)
    with pytest.raises(ValueError, match="已闭合、全开"):
        reflection_parts("夹爪半开未夹住碗沿。立即闭合夹爪。", allow_half_open=False)


def test_s64_dual_column_rescues_clean_short_perturbed_recovery():
    steps = [{"action": make_action(z=2.0), "reflection": ""} for _ in range(7)]
    steps[0] = {
        "action": make_action(x=4.0, y=3.0),
        "reflection": "奶酪盒偏移且夹爪偏右后。立即前移、左移。",
    }
    report = assess_critical_states(
        steps,
        perturbed=True,
        terminal_success=True,
        active_release=True,
        collateral_disturbed=False,
    )
    assert report["col_a_legacy_count_pass"] is False
    assert report["col_b_s64_critical_state_pass"] is True
    assert report["rescued_by_s64"] is True
    assert report["terminal_success"] is True
    assert report["active_gripper_release"] is True
    assert report["collateral_disturbed"] is False

    # Missing step-0 reflection fails §6.4.
    bad = deepcopy(steps)
    bad[0]["reflection"] = ""
    bad[2] = {"action": make_action(z=2.0), "reflection": "夹爪偏低。立即抬升。"}
    bad_report = assess_critical_states(bad, perturbed=True)
    assert bad_report["col_b_s64_critical_state_pass"] is False


def _panel_cases(n, pass_count, *, parity_override=None, overflow_idx=None):
    rows = {}
    for i in range(n):
        cid = f"case-{i:03d}"
        rows[cid] = {
            "case": cid,
            "suite": "libero_spatial",
            "category": "libero_spatial",
            "task_id": i % 10,
            "success": i < pass_count,
            "decisions": 10,
            "json_valid": 10,
            "valid": 10,
            "overflow": i == overflow_idx,
            "initial_sha": f"init-{i}",
            "reset_sha": f"reset-{i}",
            "first_frame": f"frame-{i}",
            "seed": 0,
            "sim_seed": i,
        }
    if parity_override:
        cid, field, val = parity_override
        rows[cid][field] = val
    return rows


def test_paired_gate_enforces_non_degradation_and_parity(tmp_path):
    ref_reg = _panel_cases(80, 33)
    cand_pass = _panel_cases(80, 33)
    ok = compare_panel("regular", ref_reg, cand_pass, require_full=True)
    assert ok["gate_pass"] is True
    assert ok["gate_verdict"] == "PASS_NON_DEGRADING"
    assert ok["paired"]["both_pass"] == 33 and ok["parity_mismatch_count"] == 0

    cand_drop = _panel_cases(80, 31)
    drop = compare_panel("regular", ref_reg, cand_drop, require_full=True)
    assert drop["gate_pass"] is False
    assert drop["gate_verdict"] == "FAIL_ROLLBACK_REQUIRED"
    assert drop["delta_success"] == -2 and drop["paired"]["ref_only_LOSS"] == 2

    cand_parity = _panel_cases(80, 35, parity_override=("case-000", "reset_sha", "tampered"))
    bad_parity = compare_panel("regular", ref_reg, cand_parity, require_full=True)
    assert bad_parity["gate_pass"] is False
    assert bad_parity["parity_mismatch_count"] == 1

    cand_ovf = _panel_cases(80, 35, overflow_idx=0)
    assert compare_panel("regular", ref_reg, cand_ovf, require_full=True)["gate_pass"] is False

    # Multi-panel aggregate fails if any single panel drops (even if total rises).
    overall = evaluate_panels(
        {"regular": ref_reg, "dynamic": _panel_cases(60, 16)},
        {"regular": cand_drop, "dynamic": _panel_cases(60, 20)},
        hardware="A800-SM80",
    )
    assert overall["overall_gate"] == "FAIL_ROLLBACK_REQUIRED"

    # CLI round-trip via temporary JSON files.
    import json

    ref_file = tmp_path / "ref.json"
    cand_file = tmp_path / "cand.json"
    out_file = tmp_path / "out.json"
    ref_file.write_text(json.dumps({"s1novqa": {"regular": _panel_cases(4, 2)}}), encoding="utf-8")
    cand_file.write_text(json.dumps({"cand": {"regular": _panel_cases(4, 2)}}), encoding="utf-8")
    assert load_panel_cases(ref_file, "regular", "s1novqa")["case-000"]["success"] is True
    rc = paired_main(
        [
            "--ref",
            str(ref_file),
            "--ref-model",
            "s1novqa",
            "--cand",
            str(cand_file),
            "--cand-model",
            "cand",
            "--panels",
            "regular",
            "--allow-partial",
            "--out",
            str(out_file),
            "--fail-on-degradation",
        ]
    )
    assert rc == 0
    assert read(out_file)["overall_gate"] == "PASS_NON_DEGRADING"


def test_round2_progress_examples_and_readme():
    files = sorted(ROOT.glob("*.json"))
    assert len(files) == 7
    guide = (ROOT / "README.md").read_text(encoding="utf-8")
    summary = {}
    failed = omitted = kept = nonempty = folded_cases = 0
    for path in files:
        case = read(path)
        assert case["sample"] == path.stem
        assert case["training_published"] is False
        assert case["checks"]["publish_blocked"] is True
        assert case["checks"]["batch_pass"] is False
        assert case["checks"]["batch_status"] == "held_pending_primary_gemini_klink_quota"
        rendered = trace(case)
        assert case["memory"] in rendered
        assert "publish_blocked=true" in rendered
        # Verify active_context offline folding works on every case with recorded events.
        first_event = next(
            (
                (tier, comp["events"][0]["after"])
                for tier, comp in case["compression"].items()
                if comp["events"]
            ),
            None,
        )
        if first_event is not None:
            pv = preview(case, *first_event)
            assert pv["removed"]
            folded_cases += 1
        # Fail closed if someone falsely flips batch_pass or publish_blocked.
        tampered = deepcopy(case)
        tampered["checks"]["publish_blocked"] = False
        with pytest.raises(ValueError, match="batch_pass"):
            trace(tampered)
        ex = sum(c["executed"] for c in case["compression"].values())
        om = sum(c["omitted"] for c in case["compression"].values())
        te = len(case["verified_steps"])
        assert f"]({path.name})" in guide
        assert f"| {ex} → {ex - om} | {te} |" in guide
        summary[path.stem] = (ex, om, te, case["terminal_label"])
        failed += ex
        omitted += om
        kept += te
        nonempty += len(case["critical"])
    assert folded_cases == 5
    assert summary == {
        "between-dishes-slip": (75, 19, 8, "open_clear"),
        "bowl-rim-release": (73, 4, 7, "open_clear"),
        "cabinet-bowl-release": (57, 19, 8, "open_clear"),
        "cheese-perturbed-short": (77, 12, 7, "open_clear"),
        "dressing-slip-basket": (52, 0, 7, "residual_contact"),
        "ramekin-bowl-perturbed": (77, 16, 7, "open_clear"),
        "wine-cabinet-release": (31, 0, 10, "open_clear"),
    }
    assert f"七例共 {failed} 步学生失败历史，离线折叠 {omitted} 步" in guide
    assert f"{kept} 步教师动作完整保留，{nonempty} 条关键步短反思" in guide
    for part in guide.split("](")[1:]:
        dest = part.split(")", 1)[0].split("#", 1)[0]
        assert (ROOT / dest).is_file()
