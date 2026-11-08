"""Point-to-plane similarity fit of a photo-derived surface onto the scan: recovers a known registration error; the summary of the per-case results."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from foot3d_ref_similarity import FAMILIES, REGIONS, decompose, fit_similarity, move, summarise  # noqa: E402


def ellipsoid(n, rng, axes=(130.0, 45.0, 40.0), centre=(0.0, 0.0, 45.0)):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = d * np.array(axes) + np.array(centre)
    nrm = d / np.array(axes)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return q, nrm


def test_planar_similarity_fit_removes_a_known_translation_scale_and_yaw():
    rng = np.random.default_rng(0)
    Q, N = ellipsoid(20000, rng)
    c = Q.mean(0)
    yaw = np.radians(0.6)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    A_true, b_true = 1.012 * Rz, np.array([1.4, -0.6, 0.0])
    P = move(ellipsoid(8000, rng)[0], c, A_true, b_true)
    A, b, cur = fit_similarity(P, Q, N, c, trim_mm=8.0, family='planar4')
    _, j = cKDTree(Q).query(cur)
    resid = np.abs(np.einsum('ij,ij->i', N[j], cur - Q[j]))
    assert np.median(resid) < 0.3
    d = decompose(A, b, np.array([0.0, 1.0]))
    assert d['scale_percent'] == pytest.approx(-1.2, abs=0.15) and d['rot_deg'][2] == pytest.approx(-0.6, abs=0.15)
    assert abs(d['t_z']) < 1e-9                                       # the planar family does not move the height
    assert set(FAMILIES) >= {'sim7', 'planar4', 'planar3', 'trans2', 'trans3'}


def test_translation_only_family_leaves_scale_and_rotation_alone():
    rng = np.random.default_rng(1)
    Q, N = ellipsoid(20000, rng)
    c = Q.mean(0)
    P = Q[:6000] + np.array([2.0, 0.0, 0.0])
    A, b, _ = fit_similarity(P, Q, N, c, family='trans2')
    assert A == pytest.approx(np.eye(3), abs=1e-12) and b[0] == pytest.approx(-2.0, abs=0.2) and b[2] == 0.0


def test_summary_lists_every_method_and_family():
    def fam(t):
        return dict(scale_percent=-0.5, rot_deg=[0.0, 0.0, 0.1], t_axial=t, t_lateral=0.1, t_z=0.0, after={r: 0.2 for r in REGIONS}, median_after=0.1, kept_after=0.9, ends_after=[0.1, 0.4])
    case = lambda t: {m: dict(before={r: 0.5 for r in REGIONS}, median_before=0.3, kept_before=0.9, ends_before=[0.0, 2.0], **{f: fam(t) for f in FAMILIES}) for m in ('FOCUS_O', 'FOUND')}
    res = {'0035': case(0.2), '0036': case(0.8), '0037': case(-0.3)}
    md = summarise(res)
    assert 'FOCUS_O' in md and 'FOUND' in md and '`planar4`' in md and '`trans2`' in md and 'FOCUS_O-FOUND' in md
