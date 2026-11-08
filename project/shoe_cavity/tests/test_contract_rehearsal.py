"""Contract rehearsal helpers (scripts/contract_rehearsal.py): the hand-written uncertainty file, the adapter, and the part-1 output
of the repository's part-1 code going through the loader (needs scikit-image for the part-1 synthetic foot)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import contract_rehearsal as R  # noqa: E402
from shoe_cavity.contract import UncertaintyModel, load_foot_input  # noqa: E402


def test_handwritten_uncertainty_follows_the_contract_text():
    d = R.handwritten_uncertainty()
    json.dumps(d, allow_nan=False)  # strict JSON
    u = UncertaintyModel.from_dict(d)
    assert u.names == R.QUANTITIES and u.source == "assumed-rehearsal"
    sd = np.sqrt(np.diag(u.cov))
    assert np.allclose(sd, [R.ASSUMED_SIGMA[n] for n in u.names])
    assert np.allclose((u.cov / np.outer(sd, sd))[np.triu_indices(len(u.names), 1)], 0.5)
    g = u.ground_vector
    assert g[u.index("BG")] == 2.0 and g[u.index("IG_GB")] == 1.9 and g[u.index("IH")] == 1.0 and g[u.index("FL")] == 0.0
    assert u.sigma_ground == R.SIGMA_GROUND and np.sqrt(u.cov_total[u.index("BG"), u.index("BG")]) > np.sqrt(u.cov[u.index("BG"), u.index("BG")])


def test_sanitise_and_adapt():
    raw = {"version": "spec-v2.4", "FL": np.float64(265.0), "qc": {"x": float("nan"), "n": np.int64(3)}, "a": np.array([1.0, np.inf])}
    assert R.count_nonfinite(raw) == 2
    m, added = R.adapt(raw, "left")
    json.dumps(m, allow_nan=False)
    assert m["qc"]["x"] is None and m["a"] == [1.0, None] and m["qc"]["n"] == 3
    assert m["footedness"] == "left" and m["units"] == "mm" and m["frame"] == "world"
    assert added[0] == "footedness" and len(added) == 3
    m2, added2 = R.adapt({**raw, "footedness": "right", "units": "mm", "frame": "world"}, "left")
    assert added2 == [] and m2["footedness"] == "right"


def test_part1_output_through_the_loader(tmp_path):
    pytest.importorskip("skimage")
    R.part1()  # puts the part-1 code of the repository on the path
    from measurement.synthetic_foot import make_foot, rigid

    V, F = make_foot(spacing=1.5, leg=False)
    V = rigid(V, 35.0, np.array([40.0, -25.0, 0.0]))
    raw = R.measure_part1(V, F, "left")
    m, added = R.adapt(raw, "left")
    assert "footedness" in added and "planes" in m and "ball" in m["planes"]
    R.write_foot_input(tmp_path, V, F, m, R.handwritten_uncertainty())
    fi = load_foot_input(tmp_path)
    assert fi.frame is not None and not fi.frame.mirrored
    err = R.plane_frame_error(fi)
    assert err["canonical_offset_mm"] < 0.05 and err["canonical_angle_deg"] < 0.05  # the planes follow the mesh into the canonical frame ...
    assert err["as_written_offset_mm"] > 5.0 and err["as_written_angle_deg"] > 20.0  # ... as written they are in the posed world frame
    assert max(abs(v) for v in fi.consistency.values()) < 0.05  # part 2 re-measures the delivered mesh and agrees
    # metres in foot_mm.obj are refused with the units message
    R.write_foot_input(tmp_path / "m", V / 1000.0, F, m, R.handwritten_uncertainty())
    with pytest.raises(Exception, match="units"):
        load_foot_input(tmp_path / "m")


def test_girth_estimates_file_contract_v11_through_the_loader(tmp_path):
    """The hand-written v1.1 files (block + uncertainty-v1.1) of the rehearsal go through the loader as the contract says; a first-contract file warns."""
    pytest.importorskip("skimage")
    R.part1()
    from measurement.synthetic_foot import make_foot, rigid

    V, F = make_foot(spacing=1.5, leg=False)
    V = rigid(V, 35.0, np.array([40.0, -25.0, 0.0]))
    m, _ = R.adapt(R.measure_part1(V, F, "left"), "left")
    if m.get("IG_GB") is None:
        pytest.skip("the part-1 synthetic foot has no IG_GB")
    p = R.probe_girth_estimates(V, F, m, tmp_path)
    assert p["used"] == ["BG", "IG_GB"] and p["measure_is_estimate"] == {"BG": True, "IG_GB": True}
    assert p["mesh_minus_estimate_mm"]["BG"] == pytest.approx(5.0) and p["mesh_minus_estimate_mm"]["IG_GB"] == pytest.approx(-8.0)
    assert p["std_after_load_mm"]["BG"] == pytest.approx(R.GIRTH_STD["BG"]) and p["std_after_load_mm"]["IG_GB"] == pytest.approx(R.GIRTH_STD["IG_GB"])
    assert not any("girth_estimate" in w for w in p["warnings"])
    assert [i for i in p["first_contract"]["warn_items"] if i.startswith("girth_")] == ["girth_estimate_missing:BG", "girth_estimate_missing:IG_GB"] and p["first_contract"]["measure_is_mesh"]
    assert p["first_contract"]["print_path"].startswith("blocked") and "girth_estimate_missing:BG" in p["first_contract"]["print_path"]
    assert p["mesh_route"] == {"measure_is_mesh": True, "used": []}
    assert p["print_path"].startswith("blocked")  # (the rehearsal's uncertainty is an assumed development estimate: that blocks the print path on its own)
