"""Task 9 package: tables and figures from the stored M3 results (no optimisation is run here)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pkg():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("make_c7_c8_package", ROOT / "scripts" / "make_c7_c8_package.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_table_rows_cover_all_tiers_and_are_consistent(pkg):
    R, F3 = pkg.load()
    rows = pkg.table_data(R, F3)
    assert [r["method"] for r in rows] == list(pkg.METHODS)
    for r in rows:
        for pre in ("syn", "f3d"):
            for key in ("tight", "loose"):
                m, lo, hi = r[f"{pre}_{key}"]
                assert 0.0 <= lo <= hi <= 1.0 and 0.0 <= m <= 1.0, (r["method"], pre, key)
    by = {r["method"]: r for r in rows}
    assert by["c1"]["syn_tight"][0] > 0.5  # a deterministic push violates the tight side most of the time
    assert by["dr"]["syn_tight"][0] < by["gauss"]["syn_tight"][0] < by["c3"]["syn_tight"][0]  # the chance tiers are tighter than ±2σ
    assert by["gauss_joint"]["syn_tight"][0] < by["gauss"]["syn_tight"][0]  # Bonferroni lowers the joint rate
    assert by["dr"]["syn_rms"][0] > by["gauss"]["syn_rms"][0]  # distribution-free needs the largest modification


def test_table_files_and_figures_are_written(pkg, tmp_path, monkeypatch):
    monkeypatch.setattr(pkg, "OUT", tmp_path)
    R, F3 = pkg.load()
    pkg.write_table(pkg.table_data(R, F3), F3["n_scans"], R)
    md = (tmp_path / "table_violation_modification.md").read_text()
    r = R["runs"]["main"]["regular"]
    assert f"{r['sigma']['ball_girth']:.2f}" in md and f"{r['sigma']['instep_girth']:.2f}" in md  # the footer σ is the one that was run, not retyped
    assert "Gaussian (SOCP)" in md and f"Foot3D scans (n = {F3['n_scans']})" in md  # (the count follows the stored summary: 12 scans under v2.2, 13 under v2.4)
    csv = (tmp_path / "table_violation_modification.csv").read_text().splitlines()
    assert csv[0] == "method,kind,population,metric,median,low,high" and len(csv) == 1 + 7 * 2 * 5
    assert "\\toprule" in (tmp_path / "table_violation_modification.tex").read_text()
    pkg.fig_sigma(R)
    pkg.fig_required(R, F3)
    for stem in ("fig_c7_violation_vs_sigma", "fig_c8_required_vs_assumed"):
        assert (tmp_path / f"{stem}.png").stat().st_size > 10000 and (tmp_path / f"{stem}.pdf").stat().st_size > 1000


def test_required_sigma_is_the_band_width_over_the_quantile_sum(pkg):
    """C8: σ_req = (hi − lo) / (z_tight + z_loose) (no tolerance) — checked against the stored numbers."""
    from scipy.stats import norm

    R, _ = pkg.load()
    r = R["runs"]["main"]["regular"]
    zsum = norm.ppf(1 - 0.01) + norm.ppf(1 - 0.10)
    for q in ("ball_width", "heel_width"):
        k = r["quantities"].index(q)
        width = r["hi"][k] - r["lo"][k]
        tol = r["tolerance_sd"][q]
        expect = max((width / zsum) ** 2 - tol**2, 0.0) ** 0.5
        assert r["required_sigma_gauss"][q] == pytest.approx(expect, rel=1e-3), q
    toe = r["toe"]
    assert toe["sigma_req_gauss"] == pytest.approx(max(((toe["hi"] - toe["lo"]) / zsum) ** 2 - toe["tolerance_sd"] ** 2, 0.0) ** 0.5, rel=1e-3)
