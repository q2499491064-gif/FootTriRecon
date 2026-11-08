import numpy as np
import pytest

from measurement import region_deviation as rd
from measurement.chamfer import point_to_surface
from measurement.synthetic_foot import half_ellipsoid

# an open half-ellipsoid standing on the floor as a stand-in foot: heel at x = -125, toes toward +x, medial side -y (left foot)
FRAME = dict(axis=[1.0, 0.0], medial=[0.0, -1.0], s0=-125.0, FL=250.0, z_c=0.0, side='L')
P = dict(n=4000)


@pytest.fixture(scope='module')
def dome():
    return half_ellipsoid(125.0, 45.0, 60.0, n_u=180, n_v=60, closed=False)


def test_closest_on_surface_matches_point_to_surface(dome):
    V, F = dome
    pts = np.random.default_rng(1).normal(0, 40, (500, 3)) + [0, 0, 30]
    d, q, f = rd.closest_on_surface(pts, V, F)
    assert np.allclose(d, point_to_surface(pts, V, F), atol=1e-9)
    assert np.allclose(np.linalg.norm(pts - q, axis=1), d)


def test_identical_mesh_reads_zero(dome):
    V, F = dome
    r = rd.evaluate(V, F, V, F, 'L', modes=('r0',), frame=FRAME, params=P)
    for z in rd.ZONES:
        assert abs(r['modes']['r0']['zones'][z]['scan_to_mesh']['mean']) < 1e-6


@pytest.mark.parametrize('off', [1.0, -1.0])
def test_offset_and_sign(dome, off):
    V, F = dome
    vn = rd.outward_normals(V, F)[0]
    r = rd.evaluate(V, F, V + off * vn, F, 'L', modes=('r0',), frame=FRAME, params=P)
    for z in rd.ZONES:
        for direction in ('scan_to_mesh', 'mesh_to_scan'):
            assert abs(r['modes']['r0']['zones'][z][direction]['mean'] - off) < 0.1, (z, direction)


def test_far_points_kept_and_counted(dome):
    V, F = dome
    vn = rd.outward_normals(V, F)[0]
    bump = (np.linalg.norm(V - [0, 0, 60], axis=1) < 20).astype(float)
    base = rd.evaluate(V, F, V, F, 'L', modes=('r0',), frame=FRAME, params=P)['modes']['r0']['whole']['scan_to_mesh']
    r = rd.evaluate(V, F, V + 15 * bump[:, None] * vn, F, 'L', modes=('r0',), frame=FRAME, params=P)['modes']['r0']['whole']['scan_to_mesh']
    assert r['n'] == base['n'] and r['far_frac'] > 0.01 and base['far_frac'] == 0


def test_planar_icp_recovers_pose(dome):
    V, F = dome
    a = np.radians(1.5)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Vp = V @ R.T + [1.0, 0.5, 0.0]
    r = rd.evaluate(V, F, Vp, F, 'L', modes=('r0', 'planar'), frame=FRAME, params=P)
    reg = r['modes']['planar']['registration']
    back = Vp @ np.array(reg['R']).T + np.array(reg['t'])
    assert np.abs(back - V).max() < 0.2
    assert abs(r['modes']['planar']['zones']['toe']['scan_to_mesh']['mean']) < 0.1
    assert abs(r['modes']['r0']['zones']['toe']['scan_to_mesh']['mean']) > 0.3          # r0 keeps the pose error


def test_zone_labels():
    p = dict(rd.DEFAULTS)
    pts = np.array([[-125 + 0.9 * 250, 0, 20], [-125 + 0.1 * 250, 0, 20], [-125 + 0.5 * 250, 0, 50], [-125 + 0.7 * 250, 30, 10],
                    [-125 + 0.4 * 250, -30, 10], [-125 + 0.4 * 250, 30, 10], [-125 + 0.72 * 250, -40, 10]], float)
    nrm = np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 1, 0], [0, -1, 0], [0, 1, 0], [0, -1, 0]], float)
    lab, mth1, u = rd.zone_labels(pts, nrm, FRAME, p)
    assert list(lab) == ['toe', 'heel', 'dorsum', 'forefoot', 'waist_medial', 'waist_lateral', 'forefoot']
    assert list(mth1) == [False] * 6 + [True]


def test_sigma_r_block(dome):
    V, F = dome
    r = rd.evaluate(V, F, V, F, 'L', modes=('r0',), frame=FRAME, params=P)
    blk = rd.sigma_r_block(r)
    assert set(blk) == set(rd.ZONES + rd.EXTRA_ZONES)
    assert set(blk['toe']) == {'bias', 'sd', 'p95_abs', 'far_frac', 'n', 'corr_length_mm'}


def _fake_run(person, side, bias, sd, kind='photo_mesh'):
    s = dict(n=100, mean=bias, sd=sd, p95_abs=abs(bias) + 2 * sd, far_frac=0.0)
    return dict(person=person, side=side, kind=kind, params={}, modes=dict(r0=dict(whole=dict(scan_to_mesh=s, mesh_to_scan=s),
                                                                                  zones={z: dict(scan_to_mesh=s, mesh_to_scan=s) for z in rd.ZONES + rd.EXTRA_ZONES})))


def test_summary_pool_splits_variance():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('summ', Path(__file__).resolve().parents[1] / 'scripts' / 'region_deviation_summary.py')
    summ = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(summ)
    # person A: left groups +1, +3 (foot mean +2), right +2 -> person bias +2; person B: +4 on both feet; surface SD 1 everywhere
    runs = [_fake_run('A', 'L', 1.0, 1.0), _fake_run('A', 'L', 3.0, 1.0), _fake_run('A', 'R', 2.0, 1.0), _fake_run('B', 'L', 4.0, 1.0), _fake_run('B', 'R', 4.0, 1.0)]
    pl = summ.pool(runs, 'r0', 'scan_to_mesh')['heel']['pooled']
    assert pl['bias'] == pytest.approx(3.0)                     # persons weigh the same: (2 + 4) / 2, not the group mean 2.8
    assert pl['sd_surface'] == pytest.approx(1.0)
    assert pl['sd_between_groups'] == pytest.approx((0.5 * 0.5) ** 0.5)  # A: left groups +-1 around +2 with weight 1/4 each -> var 0.5; B: 0
    assert pl['sd_between_persons'] == pytest.approx(1.0)
    assert pl['sd_total'] ** 2 == pytest.approx(1.0 + 0.25 + 1.0)
    assert (pl['n_persons'], pl['n_feet'], pl['n_groups']) == (2, 4, 5)


def test_corr_length_reads_a_known_field(dome):
    # sum of many Gaussian bumps of width w, centres area-uniform: covariance exp(-h^2 / (4 w^2)), so the correlation is 1/e at h = 2 w.  The zone mean taken
    # off biases the estimate low once 2 w nears the zone size (about -20 % at 16 mm, -30 % at 24 mm on this dome); at 10 mm it is within 10 %
    V, F = dome
    vn = rd.outward_normals(V, F)[0]
    rng = np.random.default_rng(3)
    w = 5.0
    c, _ = rd.sample_faces(V, F, np.arange(len(F)), 4000, rng)
    a = rng.normal(0, 1, 4000)
    f = np.zeros(len(V))
    for k in range(0, 4000, 500):
        d2 = ((V[:, None, :] - c[None, k:k + 500]) ** 2).sum(-1)
        f += (np.exp(-d2 / (2 * w * w)) * a[k:k + 500]).sum(1)
    f *= 0.5 / f.std()
    r = rd.evaluate(V, F, V + f[:, None] * vn, F, 'L', modes=('r0',), frame=FRAME, params=dict(n=8000))
    assert r['modes']['r0']['whole']['scan_to_mesh']['corr_length_mm'] == pytest.approx(2 * w, rel=0.15)
