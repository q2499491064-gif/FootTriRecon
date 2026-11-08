"""b4_ends_delivery: the summary of the shares and the sphere-ray inliers (the measurement itself needs the photo inputs and is run on the data repository)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import b4_ends_delivery as ed  # noqa: E402
from direct_measure.geometry import Camera  # noqa: E402
from direct_measure.measure import Params  # noqa: E402


def row(toe_share, heel_share, toe_z=6.0):
    var = {n: dict(heel=0.8 * heel_share, toe=0.8 * toe_share, heel_share=heel_share, toe_share=toe_share, FL=0.8 * (heel_share + toe_share)) for n in ed.VARIANTS}
    ray = {v: {e: dict(n=100, classes={'toe': 0.5, 'contact': 0.3, 'no_chord': 0.2} if e == 'toe' else {'heel': 0.6, 'dorsal': 0.4}, end_class_share=0.5 if e == 'toe' else 0.6,
                       applied_share_mean=0.48 if e == 'toe' else 0.6) for e in ('heel', 'toe')} for v in ed.VIEWS}
    return dict(group='g', b_end_mm=-0.8, base=dict(toe_z=toe_z, heel_z=25.0, toe_rho=14.0, heel_rho=36.0), variants=var, rays=ray)


def test_the_summary_gives_mean_se_and_the_pooled_class_composition_of_the_sphere_rays():
    rows = [row(0.4, 0.9), row(0.5, 0.8), row(0.6, 1.0)]
    s = ed.summarize(rows)
    assert s['shares']['deployed/toe']['mean'] == pytest.approx(0.5) and s['shares']['deployed/toe']['n'] == 3
    assert s['shares']['deployed/toe']['se'] == pytest.approx(0.1 / np.sqrt(3))
    comp = s['rays']['toe/all']
    assert comp['composition']['contact'] == pytest.approx(0.3) and comp['end_class_share'] == pytest.approx(0.5) and comp['n_mean'] == pytest.approx(300)
    assert s['rays']['heel/top']['composition']['dorsal'] == pytest.approx(0.4)
    assert s['sphere']['toe_z']['mean'] == pytest.approx(6.0)
    md = ed.markdown(rows, s, 'remap')
    assert 'contact 0.30' in md and 'deployed' in md


def test_sphere_inliers_are_the_rays_tangent_to_the_sphere_within_the_limit_and_reach():
    K = np.array([[2000.0, 0, 320], [0, 2000.0, 240], [0, 0, 1]])
    R = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])             # camera above the origin, looking down
    cam = Camera(K, np.zeros(5), R, -R @ np.array([0.0, 0.0, 500.0]), (640, 480))
    rho = 20.0
    centre = np.array([0.0, 0.0, 20.0])
    # contour pixels on the image of the circle of radius rho (the rays are tangent to the sphere there) and pixels well outside it
    ang = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    ring = np.array([[320 + 2000 * rho * np.cos(a) / (500 - 20), 240 - 2000 * rho * np.sin(a) / (500 - 20)] for a in ang])
    far = ring[:10] * 1.0 + np.array([200.0, 0.0])
    contours = [np.vstack([ring, far])]
    res = dict(axis=[1.0, 0.0], heel_rho=rho, toe_rho=rho, acropodion=[rho, 0.0, 20.0], pternion=[-rho, 0.0, 20.0])
    inl = ed.sphere_inliers(res, Params(), [cam], contours, 'toe')[0]
    assert inl[:60].all() and not inl[60:].any()
