import json

import numpy as np
import pytest

from shoe_cavity.base_last import BASE_LASTS, DOCS, load_base_last, reference_foot
from shoe_cavity.config import ShoeConfig
from shoe_cavity.last_metrics import evaluate_last, lattice_style, style_vector

KEEP = ("ball_width", "ball_girth", "heel_width", "toe_thickness", "ball_height", "heel_protrusion")


@pytest.fixture(scope="module")
def lasts():
    return load_base_last("openrun"), load_base_last("gb")


@pytest.fixture(scope="module")
def planes_and_foot():
    fi = reference_foot(load_base_last("openrun").length, ShoeConfig())
    t = fi.targets()
    return t.foot_planes(), t


def test_unknown_base_last_is_refused():
    with pytest.raises(KeyError):
        load_base_last("nope")
    assert set(BASE_LASTS) == {"openrun", "gb"} and all(p.parent == DOCS for p in BASE_LASTS.values())


def test_gb_base_last_has_the_gb_proportions_in_the_reference_planes(lasts, planes_and_foot):
    op, gb = lasts
    planes, foot = planes_and_foot
    cfg = ShoeConfig()
    q0, q1 = evaluate_last(op, planes, cfg), evaluate_last(gb, planes, cfg)
    assert q0["instep_girth"] - q0["ball_girth"] < -7.0  # the template is 8 mm below the GB proportion
    # the base last was shaped in the planes of frame version 1 (the lattice origin as the heel point): exact there, 0.1 mm off in version 2
    cfg1 = ShoeConfig()
    cfg1.bands.heel_point_x = 0.0
    fi1 = reference_foot(op.length, cfg1)
    p1, foot1 = fi1.targets().foot_planes(), fi1.targets()
    r1, r0 = evaluate_last(gb, p1, cfg1), evaluate_last(op, p1, cfg1)
    assert r1["instep_girth"] - r1["ball_girth"] == pytest.approx(3.0, abs=0.05)  # GB/T 3293 table 6, men 255: +3
    assert r0["instep_height"] - foot1.IH > 12.0
    assert r1["instep_height"] - foot1.IH == pytest.approx(5.0, abs=0.05)
    assert q1["instep_girth"] - q1["ball_girth"] == pytest.approx(3.0, abs=0.15)
    assert q1["instep_height"] - foot.IH == pytest.approx(5.0, abs=0.15)
    for k in KEEP:  # ball width / girth, heel width, toe thickness, ball height, heel protrusion are not touched
        assert r1[k] == pytest.approx(r0[k], abs=0.02), k
        assert q1[k] == pytest.approx(q0[k], abs=0.5), k  # the frame-2 planes lie 4.75 mm further forward on the last


def test_gb_base_last_keeps_the_sole_and_the_style(lasts):
    op, gb = lasts
    assert gb.length == op.length and gb.P.shape == op.P.shape
    np.testing.assert_allclose(gb.P[:, :, 0], op.P[:, :, 0], atol=1e-9)  # x locked
    np.testing.assert_allclose(gb.P[:, :, 2].min(axis=1), op.P[:, :, 2].min(axis=1), atol=1e-9)  # sole level per station
    s0, s1 = style_vector(lattice_style(op)), style_vector(lattice_style(gb))
    for k in s0:
        assert s1[k] == pytest.approx(s0[k], abs=0.02), k


def test_reshaping_is_smooth_and_confined_to_the_waist_to_forefoot_zone(lasts):
    op, gb = lasts
    d = np.linalg.norm(gb.P - op.P, axis=-1)  # control-point displacement per station
    s = op.P[:, :, 0].mean(axis=1) / op.length
    assert d[s < 0.12].max() < 0.5  # heel cup untouched
    assert d[s > 0.9].max() < 0.5  # toe box untouched
    assert 4.0 < d.max() < 13.0
    rec = json.loads((DOCS / "openrun42_gb_preshape.json").read_text(encoding="utf-8"))
    assert rec["deformation"]["surface_max_mm"] < 10.0 and rec["deformation"]["surface_rms_mm"] < 3.0
    assert rec["IG_GB_minus_BG"]["after"] == pytest.approx(3.0, abs=0.05)
