"""Environment record in result files and the cross-run reproducibility tolerance."""
import copy
import json

import pytest

from shoe_cavity.envinfo import REPRODUCIBILITY_TOLERANCE, compare_job_records, environment_record, with_environment


def test_environment_record_names_the_numerical_stack_and_the_solvers():
    e = environment_record()
    assert json.loads(json.dumps(e)) == e  # JSON-ready
    assert {"numpy", "scipy"} <= set(e["packages"]) and e["python"]
    if e["solver_attempts"] is not None:  # cvxpy installed
        assert e["solver_attempts"][0] == {"solver": "CLARABEL"} and {a["solver"] for a in e["solver_attempts"]} >= {"SCS", "OSQP"}
        assert {"cvxpy", "clarabel"} <= set(e["packages"])
    assert e["reproducibility_tolerance"] == REPRODUCIBILITY_TOLERANCE
    # the outputs decide; the design variables are a reference only (decision thread, 2026-10-16)
    assert REPRODUCIBILITY_TOLERANCE == {"allowance_mm": 0.01, "surface_max_mm": 0.15, "violation_rate_pp": 0.15, "design_variable_mm_reference": 1.0}


def test_with_environment_does_not_touch_its_input():
    rec = {"runs": {"a": 1}}
    out = with_environment(rec)
    assert "environment" not in rec and out["runs"] == rec["runs"] and out["environment"]["python"]
    assert with_environment(out)["environment"]["python"] == out["environment"]["python"]  # replaced, not nested


def job():
    mc = {
        "kind": "gauss",
        "n": 10000,
        "per_quantity": {"ball_girth": {"tight": 0.0101, "loose": 0.4102, "std_allowance": 1.9}},
        "toe": {"tight": 0.0, "loose": 0.0, "mean_allowance": 15.1},
        "any_tight": 0.0418,
        "any_loose": 0.6911,
    }
    base = {"allowance": {"ball_girth": 3.4, "heel_protrusion": None}, "graded_allowance": {"ball_girth": 0.5},
            "size": {"n_size": -5.0, "status": "feasible"}, "deformation": {"surface_max_mm": 6.2}}
    return {"designs": {"gauss": {**copy.deepcopy(base), "d": [0.0, 1.0, -2.0], "mc": {"gauss": mc, "t": copy.deepcopy(mc)}, "iterations": 6},
                        "c3": {**copy.deepcopy(base), "d": [0.5, 0.5, 0.5], "mc": {"gauss": copy.deepcopy(mc)}, "iterations": 3}}}


def test_identical_records_reproduce_and_solver_noise_is_within_tolerance():
    a = job()
    assert compare_job_records(a, copy.deepcopy(a))["within_tolerance"]
    b = copy.deepcopy(a)
    b["designs"]["gauss"]["d"][1] += 0.15  # a solver-version drift of the size seen between runs
    b["designs"]["gauss"]["mc"]["gauss"]["any_loose"] += 0.0006  # 0.06 pp
    b["designs"]["gauss"]["iterations"] += 2  # iteration counts are not compared
    b["designs"]["gauss"]["mc"]["gauss"]["toe"]["mean_allowance"] += 0.005  # a length (compared against the allowance limit), not a rate
    b["designs"]["gauss"]["mc"]["gauss"]["per_quantity"]["ball_girth"]["std_allowance"] += 1.0  # a spread, not compared
    r = compare_job_records(b, a)
    assert r["within_tolerance"] and r["max_design_variable_diff_mm"] == pytest.approx(0.15) and r["design_variable_within_reference"]
    assert r["max_violation_rate_diff_pp"] == pytest.approx(0.06)


def test_a_larger_drift_is_outside_the_tolerance():
    a = job()
    d = copy.deepcopy(a)
    d["designs"]["c3"]["d"][2] -= 1.25
    r = compare_job_records(d, a)
    # the design variables are a reference: 1.25 mm in a flat direction, outputs unchanged → still reproduced, but reported
    assert r["within_tolerance"] and not r["design_variable_within_reference"]
    assert r["where_design_variable"] == "c3" and r["max_design_variable_diff_mm"] == pytest.approx(1.25)
    assert r["by_design"]["c3"]["design_variable_mm"] == pytest.approx(1.25) and r["by_design"]["gauss"]["design_variable_mm"] == 0.0
    out = copy.deepcopy(a)  # the outputs the conclusions rest on carry the tight limits
    out["designs"]["gauss"]["allowance"]["ball_girth"] += 0.03
    r = compare_job_records(out, a)
    assert not r["within_tolerance"] and r["where_allowance"] == "gauss/allowance/ball_girth" and r["max_allowance_diff_mm"] == pytest.approx(0.03)
    out = copy.deepcopy(a)
    out["designs"]["c3"]["mc"]["gauss"]["toe"]["mean_allowance"] += 0.05
    assert compare_job_records(out, a)["where_allowance"] == "c3/mc/gauss/toe" and not compare_job_records(out, a)["within_tolerance"]
    out = copy.deepcopy(a)
    out["designs"]["gauss"]["deformation"]["surface_max_mm"] += 0.3
    assert not compare_job_records(out, a)["within_tolerance"] and compare_job_records(out, a)["where_surface_max"] == "gauss"
    out = copy.deepcopy(a)
    out["designs"]["c3"]["size"]["n_size"] = -4.0  # another selected size is a different design, whatever the numbers say
    r = compare_job_records(out, a)
    assert r["size_mismatch"] == ["c3"] and not r["within_tolerance"]
    v = copy.deepcopy(a)
    v["designs"]["gauss"]["mc"]["t"]["per_quantity"]["ball_girth"]["loose"] += 0.002  # 0.2 pp
    r = compare_job_records(v, a)
    assert not r["within_tolerance"] and r["where_violation_rate"].startswith("gauss/t/per_quantity/ball_girth/loose")
    m = copy.deepcopy(a)
    del m["designs"]["c3"]  # a missing design is a difference too
    assert compare_job_records(m, a)["designs_only_in_old"] == ["c3"] and not compare_job_records(m, a)["within_tolerance"]


def test_the_limits_of_the_three_outputs():
    a = job()

    def moved(path, delta):
        b = copy.deepcopy(a)
        node = b["designs"]["gauss"]
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] += delta
        return compare_job_records(b, a)["within_tolerance"]

    assert moved(["allowance", "ball_girth"], 0.009) and not moved(["allowance", "ball_girth"], 0.012)  # 0.01 mm
    assert moved(["deformation", "surface_max_mm"], 0.14) and not moved(["deformation", "surface_max_mm"], 0.16)  # 0.15 mm (0.101 was seen)
    assert moved(["mc", "gauss", "any_loose"], 0.0014) and not moved(["mc", "gauss", "any_loose"], 0.0016)  # 0.15 pp
