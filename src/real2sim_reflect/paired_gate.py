"""Paired win/loss comparator and strict per-panel non-degradation gate.

Compares a candidate run against a reference run across embodied panels
(regular / plus / dynamic) while enforcing five-field initial scene parity
(initial_sha, reset_sha, first_frame, seed, sim_seed), protocol validity,
zero context overflow, and zero per-panel success regression.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

EXPECTED_DENOM = {"regular": 80, "plus": 80, "dynamic": 60}
PARITY_FIELDS = ("initial_sha", "reset_sha", "first_frame", "seed", "sim_seed")


def load_panel_cases(source: Path, panel: str, model_key: str | None = None) -> dict[str, dict]:
    """Load per-case dicts either from a consolidated cases.json or a run directory."""
    if source.is_file():
        data = json.loads(source.read_text(encoding="utf-8"))
        if model_key and model_key in data:
            data = data[model_key]
        if panel in data and isinstance(data[panel], dict):
            return data[panel]
        return {k: v for k, v in data.items() if isinstance(v, dict) and v.get("panel", panel) == panel}

    candidates = []
    panel_dir = source / panel
    search_root = panel_dir if panel_dir.is_dir() else source
    for path in sorted(search_root.rglob("result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("panel") and row.get("panel") != panel:
            continue
        if model_key and row.get("model") and row.get("model") != model_key:
            continue
        case_id = row.get("case") or path.parent.name
        candidates.append((case_id, row))
    return dict(candidates)


def case_metrics(row: dict) -> dict:
    """Normalize per-case metrics across consolidated cases.json and result.json layouts."""
    success = bool(row.get("success"))
    decisions = int(row.get("decisions", row.get("turns", 0)))
    json_valid = int(row.get("json_valid", decisions if row.get("json_ok", True) else 0))
    valid_exec = int(row.get("valid", row.get("executable", decisions)))
    overflow = bool(row.get("overflow", False))
    protocol_valid = bool(
        row.get(
            "protocol_valid",
            (not overflow) and (valid_exec == decisions) and (json_valid == decisions),
        )
    )
    return {
        "success": success,
        "decisions": decisions,
        "json_valid": json_valid,
        "valid_exec": valid_exec,
        "overflow": overflow,
        "protocol_valid": protocol_valid,
        "reflections": int(row.get("reflections", 0)),
        "category": row.get("category") or row.get("suite") or "unknown",
        "suite": row.get("suite") or "unknown",
        "task_id": row.get("task_id"),
    }


def compare_panel(
    panel: str,
    ref_cases: dict[str, dict],
    cand_cases: dict[str, dict],
    *,
    require_full: bool = True,
) -> dict:
    """Compute paired win/loss breakdown and evaluate the strict non-degradation gate."""
    ref_ids = set(ref_cases)
    cand_ids = set(cand_cases)
    common = sorted(ref_ids & cand_ids)
    missing_in_cand = sorted(ref_ids - cand_ids)
    extra_in_cand = sorted(cand_ids - ref_ids)

    parity_mismatches = []
    both_pass, ref_only, cand_only, both_fail = [], [], [], []
    subgroups = defaultdict(lambda: {"n": 0, "ref": 0, "cand": 0, "ref_only": 0, "cand_only": 0})
    ref_tasks = defaultdict(lambda: [0, 0])
    cand_tasks = defaultdict(lambda: [0, 0])
    agg = {"ref": defaultdict(int), "cand": defaultdict(int)}

    for cid in common:
        r, c = ref_cases[cid], cand_cases[cid]
        for field in PARITY_FIELDS:
            if field in r and field in c and r[field] != c[field]:
                parity_mismatches.append({"case": cid, "field": field, "ref": r[field], "cand": c[field]})
        rm, cm = case_metrics(r), case_metrics(c)
        for side, metrics in (("ref", rm), ("cand", cm)):
            agg[side]["n"] += 1
            agg[side]["success"] += int(metrics["success"])
            agg[side]["decisions"] += metrics["decisions"]
            agg[side]["json_valid"] += metrics["json_valid"]
            agg[side]["valid_exec"] += metrics["valid_exec"]
            agg[side]["overflow"] += int(metrics["overflow"])
            agg[side]["protocol_valid"] += int(metrics["protocol_valid"])
            agg[side]["reflections"] += metrics["reflections"]

        sg = subgroups[rm["category"]]
        sg["n"] += 1
        sg["ref"] += int(rm["success"])
        sg["cand"] += int(cm["success"])

        if rm["success"] and cm["success"]:
            both_pass.append(cid)
        elif rm["success"] and not cm["success"]:
            ref_only.append(cid)
            sg["ref_only"] += 1
        elif not rm["success"] and cm["success"]:
            cand_only.append(cid)
            sg["cand_only"] += 1
        else:
            both_fail.append(cid)

        if rm["task_id"] is not None:
            tk = f"{rm['suite']}-{int(rm['task_id']):02d}"
            ref_tasks[tk][0] += int(rm["success"])
            ref_tasks[tk][1] += 1
            cand_tasks[tk][0] += int(cm["success"])
            cand_tasks[tk][1] += 1

    n = len(common)
    ref_succ = agg["ref"]["success"]
    cand_succ = agg["cand"]["success"]
    ref_json_rate = agg["ref"]["json_valid"] / max(1, agg["ref"]["decisions"])
    cand_json_rate = agg["cand"]["json_valid"] / max(1, agg["cand"]["decisions"])
    ref_exec_rate = agg["ref"]["valid_exec"] / max(1, agg["ref"]["decisions"])
    cand_exec_rate = agg["cand"]["valid_exec"] / max(1, agg["cand"]["decisions"])
    ref_zero_tasks = sorted(k for k, (succ, _) in ref_tasks.items() if succ == 0)
    cand_zero_tasks = sorted(k for k, (succ, _) in cand_tasks.items() if succ == 0)

    full_denom_ok = (not require_full) or (n == EXPECTED_DENOM.get(panel, n) and not missing_in_cand)
    parity_ok = not parity_mismatches
    non_degrading = (
        full_denom_ok
        and parity_ok
        and cand_succ >= ref_succ
        and agg["cand"]["overflow"] == 0
        and cand_json_rate >= ref_json_rate - 1e-9
        and cand_exec_rate >= ref_exec_rate - 1e-9
    )

    return {
        "panel": panel,
        "n_paired": n,
        "expected_denom": EXPECTED_DENOM.get(panel),
        "missing_in_cand": missing_in_cand,
        "extra_in_cand": extra_in_cand,
        "parity_mismatches": parity_mismatches[:20],
        "parity_mismatch_count": len(parity_mismatches),
        "ref_success": ref_succ,
        "cand_success": cand_succ,
        "delta_success": cand_succ - ref_succ,
        "delta_pp": round(100.0 * (cand_succ - ref_succ) / max(1, n), 2),
        "paired": {
            "both_pass": len(both_pass),
            "ref_only_LOSS": len(ref_only),
            "cand_only_WIN": len(cand_only),
            "both_fail": len(both_fail),
            "loss_cases": ref_only,
            "win_cases": cand_only,
        },
        "ref_zero_tasks": len(ref_zero_tasks),
        "cand_zero_tasks": len(cand_zero_tasks),
        "ref_json_rate": round(ref_json_rate, 6),
        "cand_json_rate": round(cand_json_rate, 6),
        "ref_exec_rate": round(ref_exec_rate, 6),
        "cand_exec_rate": round(cand_exec_rate, 6),
        "ref_overflow": agg["ref"]["overflow"],
        "cand_overflow": agg["cand"]["overflow"],
        "ref_protocol_valid": agg["ref"]["protocol_valid"],
        "cand_protocol_valid": agg["cand"]["protocol_valid"],
        "ref_reflections": agg["ref"]["reflections"],
        "cand_reflections": agg["cand"]["reflections"],
        "subgroups": dict(sorted(subgroups.items())),
        "gate_pass": non_degrading,
        "gate_verdict": "PASS_NON_DEGRADING" if non_degrading else "FAIL_ROLLBACK_REQUIRED",
    }


def evaluate_panels(
    ref_by_panel: dict[str, dict[str, dict]],
    cand_by_panel: dict[str, dict[str, dict]],
    *,
    hardware: str,
    require_full: bool = True,
) -> dict:
    """Evaluate all requested panels and return an overall strict non-degradation verdict."""
    results = {}
    all_pass = True
    for panel, ref_cases in ref_by_panel.items():
        res = compare_panel(panel, ref_cases, cand_by_panel.get(panel, {}), require_full=require_full)
        results[panel] = res
        if not res["gate_pass"]:
            all_pass = False
    return {
        "schema_version": "paired-gate-v1",
        "hardware": hardware,
        "require_full": require_full,
        "overall_gate": "PASS_NON_DEGRADING" if all_pass else "FAIL_ROLLBACK_REQUIRED",
        "panels": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, required=True, help="Reference cases.json or run directory")
    parser.add_argument("--ref-model", default=None, help="Optional reference model key")
    parser.add_argument("--cand", type=Path, required=True, help="Candidate cases.json or run directory")
    parser.add_argument("--cand-model", default=None, help="Optional candidate model key")
    parser.add_argument("--hardware", default="A800-SM80", help="Hardware tag (keep hardware separate)")
    parser.add_argument("--panels", default="regular,plus,dynamic", help="Comma-separated panel names")
    parser.add_argument("--allow-partial", action="store_true", help="Allow partial shard smoke runs")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--fail-on-degradation", action="store_true", help="Exit 1 on gate failure")
    args = parser.parse_args(argv)

    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    ref_map = {p: load_panel_cases(args.ref, p, args.ref_model) for p in panels}
    cand_map = {p: load_panel_cases(args.cand, p, args.cand_model) for p in panels}
    summary = evaluate_panels(
        ref_map, cand_map, hardware=args.hardware, require_full=not args.allow_partial
    )
    payload = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if args.fail_on_degradation and summary["overall_gate"] != "PASS_NON_DEGRADING":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
