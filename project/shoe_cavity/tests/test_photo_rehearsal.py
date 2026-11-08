"""Photo-group rehearsal helpers (scripts/photo_rehearsal.py): the decision-item names and the aggregate summary on synthetic records.
The runs on the real groups need the private data repository and are not part of the test suite."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import photo_rehearsal as P  # noqa: E402


def test_kind_strips_tag_and_quantity():
    assert P.kind("height_steep_view (girth_estimates.BG)") == "height_steep_view"
    assert P.kind("girth_estimate_missing:BG") == "girth_estimate_missing"
    assert P.kind("provenance=dev_estimate") == "provenance=dev_estimate"


def test_kind_keeps_the_b4_prefix():
    assert P.kind("b4:view_pose_uncertain:lateral") == "b4:view_pose_uncertain"
    assert P.kind("b4:hw_sigma_exceeds_task") == "b4:hw_sigma_exceeds_task"
    assert P.kind("b4:height_steep_view (girth_estimates.BG)") == "b4:height_steep_view"


def test_stage_load_passes_the_designs_tight_only_rows(monkeypatch):
    import shoe_cavity.contract as contract

    seen = {}

    def fake(path, **kw):
        seen[kw["mode"]] = kw
        raise contract.ContractError("stop here")

    monkeypatch.setattr(contract, "load_foot_input", fake)
    rec, fi = P.stage_load(Path("nowhere"))
    assert fi is None and set(seen) == {"development", "print"}
    assert all(set(kw["tight_only"]) == {"BG", "IG_GB", "HW"} for kw in seen.values())


def test_q5_ignores_missing_values():
    assert P.q5([None, float("nan")]) == {"n": 0}
    q = P.q5([1.0, None, 3.0, 2.0])
    assert q == {"n": 3, "min": 1.0, "median": 2.0, "max": 3.0}


def _row(loose):
    return {"foot": 200.0, "last_minus_foot": 10.0, "band_upper": 4.0, "looseness_nominal": loose, "looseness_p50": loose, "looseness_p90": loose + 5.0,
            "tight_violation": 0.01, "loose_violation": 0.9}


def _case(cid, scene, block, loose, relaxed=None, extra_block=()):
    items = ["provenance=dev_estimate", "assumed_sigma_unvalidated:IH", *extra_block]
    dev = {"girth_source": "estimate" if block else "mesh_table_sigma", "blocked": False, "block": [], "warn": [*items, "height_steep_view (girth_estimates.BG)"] if block else [*items, "girth_estimate_missing:BG"], "ignore": ["intrinsics"],
           "girth": {"BG": {"mesh_minus_estimate": 4.0, "plane_offset_mm": 2.0, "plane_angle_deg": 3.0}} if block else {},
           "consistency_mm": {"FL": 1e-5}, "consistency_over_1mm": {}, "std_total": {"FL": 3.0, "FW": 2.0, "BG": 6.2, "IG_GB": 8.0, "HW": 5.3, "BW": 2.0}}
    return {
        "id": cid, "scene": scene, "tier": "tight", "group": cid, "footedness": "left",
        "export": {"exported": True, "girth_block": {"present": block}, "no_block_reason": "" if block else "bounds only"},
        "load": {"development": dev, "print": {"blocked": True, "block": [*items, *extra_block] + ([] if block else ["girth_estimate_missing:BG"]), "warn": [], "ignore": []}},
        "design": {
            "size": {"n_size": -5.0, "L_last": 250.0, "toe_allowance": 20.0, "status": "tight_first"},
            "rows": {nm: _row(loose) for nm in P.ROWS.values()}, "joint_tight": 0.05, "joint_loose": 0.99, "converged": True, "solver_status": "optimal",
            "deformation": {"surface_rms_mm": 3.0, "surface_max_mm": 9.0, "n_at_bound": 5},
            "relaxation": {"delta_tight": 0.0 if relaxed is None else 0.3, "delta_loose": 0.0, "t_tight": {} if relaxed is None else {relaxed: 0.3}, "t_loose": {}},
        },
    }


def test_summary_separates_blocks_and_counts_print_blockers():
    recs = [
        _case("a", "c5", True, 8.0),
        _case("b", "c5", True, 10.0, relaxed="heel_width"),
        _case("c", "p01", False, 30.0, extra_block=("mvp_b4_bounds_only:FL",)),
    ]
    S = P.summarise(recs)
    assert S["n_cases"] == 3 and S["n_exported"] == 3 and S["girth_block"]["n_with_block"] == 2
    assert list(S["girth_block"]["without_block"]) == ["c"]
    assert S["development"]["blocked"] == 0 and S["print"]["blocked"] == 3 == S["print"]["of"]
    assert S["print"]["blocked_by_provenance"] == 3
    # once provenance and the assumed σ are measured, only the group with the open FL / FW bounds and the missing girth block is still blocked
    beyond = S["print_blockers_beyond_provenance"]
    assert beyond["n_blocked"] == 1 and beyond["cases"] == ["c"] and set(beyond["kinds"]) == {"mvp_b4_bounds_only", "girth_estimate_missing"}
    assert S["girth_source"] == {"estimate": 2, "mesh_table_sigma": 1}
    assert S["mesh_minus_estimate_mm"]["BG"]["n"] == 2
    d = S["design"]
    assert d["rows_by_block"]["with_block"]["BG"]["median"] == 9.0 and d["rows_by_block"]["without_block"]["BG"]["median"] == 30.0
    assert d["relaxed_tight"]["n"] == 1 and d["relaxed_tight"]["quantities"] == {"heel_width": 1} and d["relaxed_tight"]["cases_by_quantity"] == {"heel_width": ["b"]}
    json.dumps(S, allow_nan=False)  # strict JSON
