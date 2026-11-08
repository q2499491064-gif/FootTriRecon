"""closed_loop_c_shortfall.py (M1 verdict, S4 and its per-quantity supplement, person bootstrap, hold-out default) and closed_loop_s5.py on synthetic records."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from shoe_cavity.fit_risk import FitCriterion, flags_from_deltas

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CRIT = FitCriterion()
CRIT_D = {"tight": CRIT.tight, "loose": CRIT.loose, "toe_window": list(CRIT.toe_window)}
MID = {"toe_allowance": 15.0, "ball_girth": 4.0, "ball_width": 2.0, "instep_girth": 3.0, "mth_width": 3.0}


def load(name):
    spec = importlib.util.spec_from_file_location(name + "_under_test", SCRIPTS / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def SF():
    return load("closed_loop_c_shortfall")


@pytest.fixture(scope="module")
def S5():
    return load("closed_loop_s5")


def record(foot, draw, db, dc, set_name):
    groups = {}
    for g, d in (("B", db), ("C", dc)):
        f = flags_from_deltas(d, CRIT)
        groups[g] = {"deltas": d, "flags": {k: int(v) for k, v in f.items()}}
    return {"foot": foot, "draw": draw, "mult": 1.0, "set": set_name, "groups": groups}


def make(rng, feet=("0035", "0036", "0037", "uq001", "uq002", "uq003", "nb01", "nb02", "nb03")):
    recs = []
    for f in feet:
        s = "foot3d" if f.isdigit() else "uq" if f.startswith("uq") else "ningbo"
        for k in range(4):
            db = {q: v + rng.normal(0, 2.0) for q, v in MID.items()}
            dc = {q: v + rng.normal(0, 1.0) for q, v in MID.items()}  # C is the tighter distribution around the middle
            recs.append(record(f, k, db, dc, s))
    return recs


def test_line_distance_is_the_nearest_line_and_the_supplement_is_one_quantity(SF):
    assert SF.line_distance(MID, CRIT_D) == pytest.approx(min(5.0, 5.0, 3.5 + 4.0, 12.1 - 4.0, 1.25 + 2.0, 6.4 - 2.0, 3.5 + 3.0, 10.7 - 3.0, 1.25 + 3.0))
    assert SF.quantity_distance(MID, "toe_allowance", CRIT_D) == 5.0
    assert SF.quantity_distance(MID, "mth_width", CRIT_D) == pytest.approx(4.25)  # only a tight line
    assert SF.quantity_distance({}, "ball_girth", CRIT_D) is None
    d = dict(MID, ball_girth=-3.0)
    assert SF.line_distance(d, CRIT_D) == pytest.approx(0.5) and SF.quantity_distance(d, "ball_girth", CRIT_D) == pytest.approx(0.5)


def test_verdict_of_m1_follows_the_interval(SF):
    assert SF.verdict_m1({"lo": -0.05, "hi": -0.01}) == "C fewer"
    assert SF.verdict_m1({"lo": 0.01, "hi": 0.05}) == "C more"
    assert SF.verdict_m1({"lo": -0.01, "hi": 0.05}) == "uncertain"


def test_person_map_averages_the_feet_of_one_person_before_the_resampling(SF):
    a = {"x1": 1.0, "x2": 3.0, "y": 0.0}
    b = {"x1": 0.0, "x2": 0.0, "y": 0.0}
    plain = SF.paired(a, b, 200, 0)
    by_person = SF.paired(a, b, 200, 0, {"x1": "X", "x2": "X"})
    assert plain["n_units"] == 3 and by_person["n_units"] == 2
    assert by_person["diff"] == pytest.approx(1.0) and plain["diff"] == pytest.approx(4 / 3)


def test_analyse_reports_the_sets_the_total_and_the_per_quantity_distance(SF):
    recs = make(np.random.default_rng(0))
    res = SF.analyse(recs, 1.0, 200, 0, None, CRIT_D)
    assert list(res) == ["foot3d", "uq", "ningbo", "total"] and res["total"]["n_feet"] == 9
    h = res["total"]["head"]
    assert h["M1"]["verdict"] in ("C fewer", "C more", "uncertain") and h["S4"]["diff"] > 0  # the tighter distribution sits farther from the lines
    assert set(h["S4_by_quantity"]) == set(SF.DESIGNED_QUANTITIES)
    dev = SF.analyse(recs, 1.0, 200, 0, list(SF.DEV_SETS), CRIT_D)
    assert list(dev) == ["foot3d", "uq", "total"] and dev["total"]["n_feet"] == 6


def test_main_reads_only_the_development_sets_unless_the_hold_out_is_asked_for(SF, tmp_path):
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in make(np.random.default_rng(1))))
    (tmp_path / "config.json").write_text(json.dumps({"criterion": CRIT_D}))
    SF.main([str(tmp_path), "--n-boot", "100"])
    dev = json.loads((tmp_path / "c_shortfall_dev.json").read_text())["sets"]
    assert "ningbo" not in dev and "合计（开发集）" in (tmp_path / "c_shortfall_dev.md").read_text()
    SF.main([str(tmp_path), "--n-boot", "100", "--include-holdout"])
    full = json.loads((tmp_path / "c_shortfall.json").read_text())["sets"]
    assert list(full) == ["foot3d", "uq", "ningbo", "total"] and full["total"]["n_feet"] == 9


def test_s5_offset_moves_the_clearance_by_exactly_x_and_lowers_the_pressing_risk(S5):
    recs = make(np.random.default_rng(2))
    cur = S5.curves(recs, CRIT, [-2.0, 0.0, 2.0], 100, 0)
    for g in ("B", "C"):
        c = [r["clearance"] for r in cur[g]]
        assert c[1] - c[0] == pytest.approx(2.0) and c[2] - c[1] == pytest.approx(2.0)
        t = [r["tight"]["rate"] for r in cur[g]]
        assert t[0] >= t[1] >= t[2]
    assert S5.slope(cur["B"], x0=-2.0, x1=2.0) <= 0
    best = S5.best_any(cur["B"])
    assert best["rate"] == min(r["any"]["rate"] for r in cur["B"]) and best["offset"] in (-2.0, 0.0, 2.0)
    assert "最低点" in S5.markdown(cur, "t")


def test_relax_rows_and_markdown_read_a_design_result(tmp_path):
    from types import SimpleNamespace as NS

    R = load("closed_loop_c_relax")
    lim = NS(g_lo=np.array([10.0, -np.inf]), g_hi=np.array([9.0, np.inf]), sigma=np.array([2.0, 1.0]))
    d = NS(limits=lim, model=NS(names=["ball_girth", "instep_height"]), t_tight=np.array([1.37, 3.0]), t_loose=np.array([0.325, 0.0]), g={"ball_girth": 9.5, "instep_height": 70.0},
           delta_tight=3.0, delta_loose=0.325, solver_status="optimal", converged=True, residual_mm=0.0)
    r = R.rows_of(NS(design=d))
    assert r["conflicted"] == ["ball_girth"] and r["relaxed_tight"] == ["ball_girth", "instep_height"] and r["relaxed_loose"] == ["ball_girth"]
    assert r["rows"]["instep_height"]["g_lo"] is None and r["rows"]["ball_girth"]["g_lo"] == 10.0
    item = {"foot": "uq011", "draw": 5, "B": r, "C": r, "matches_stored": True}
    item["C"] = dict(r, delta_diff=3.0 - 0.325, compromise_path=False)
    md = R.markdown([item, {"foot": "x", "draw": 0, "error": "boom"}])
    assert "uq011 抽样 5" in md and "不是折中值" in md and "回放失败" in md
    assert abs(R.USUAL[0] - R.USUAL[1] - R.Z_DIFF) < 1e-3


def test_measured_table_takes_several_groups_per_foot_and_clears_the_girths_that_the_file_does_not_list(tmp_path, capsys):
    T = load("closed_loop_measured_table")
    names = ["FL", "FW", "BG", "IG", "IH", "HW", "BW", "IG_GB", "TH", "BH", "HPH", "MTH_W"]
    prop = {"names": names, "bias": [1.0] * 12, "cov": (4.0 * np.eye(12)).tolist(), "sd": [2.0] * 12, "mult": 1.0, "seed": 1, "n_feet": 13, "n_draws": 12, "n": 156}
    q = ["FL", "FW", "HW", "TH", "HPH", "MTH_W", "BW", "IH"]
    rng = np.random.default_rng(0)
    rows = {f"{p}{s}{g}": rng.normal(m, 1.0, 8).tolist() for p, m in (("P01", 0.0), ("P02", 1.0)) for s, gs in (("L", "24"), ("R", "34")) for g in gs}
    (tmp_path / "p.json").write_text(json.dumps(prop))
    (tmp_path / "e.json").write_text(json.dumps({"names": q, "feet": rows}))
    sys.argv = ["x", "--prop", str(tmp_path / "p.json"), "--errors", str(tmp_path / "e.json"), "--out", str(tmp_path / "t.json")]
    T.main()
    t = json.loads((tmp_path / "t.json").read_text())
    assert sorted(t["bias_measured"]) == sorted(q) and "IG" in t["note"] and "BH" in t["note"]
    j = {n: i for i, n in enumerate(t["names"])}
    assert t["bias"][j["BG"]] == 0.0 and t["bias"][j["IG_GB"]] == 0.0 and t["sd"][j["BG"]] == pytest.approx(T.GIRTH_SD_DECISION["BG"]) and t["sd"][j["IG_GB"]] == pytest.approx(T.GIRTH_SD_DECISION["IG_GB"])
    E = np.array(list(rows.values()))
    within = np.sqrt(sum(3 * E[i : i + 4].var(axis=0, ddof=1) for i in (0, 4)) / 6)
    assert t["sd_scale"] == pytest.approx(T.rms_ratio(within, np.full(8, 2.0)))
    out = capsys.readouterr().out
    assert "rows 8 (4 feet)" in out and "repeat spread within a foot" in out
