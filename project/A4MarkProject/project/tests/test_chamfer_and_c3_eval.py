"""Chamfer evaluation (spec section 10) and a smoke run of scripts/run_c3_eval.py on fake Foot3D data."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from measurement.chamfer import chamfer, closest_point_on_triangles, evaluation_faces, noise_floor, point_to_surface, rigid_icp
from measurement.evaluation import infer_footedness
from measurement.synthetic_foot import TOES, box, half_ellipsoid, make_foot, mirror_y, rigid, write_obj

ROOT = Path(__file__).resolve().parents[1]


def test_chamfer_identical_and_shifted_meshes():
    V, F = half_ellipsoid(130, 50, 60, n_u=96, n_v=48)
    # Two independent point samples of the same surface are not at distance 0: the noise floor is about half the
    # sample spacing (about 1 mm for 10,000 points on a foot). It must shrink with more points and not hide a shift.
    floor_4k = chamfer(V, F, V, F, n=4000)['mean']
    floor_40k = chamfer(V, F, V, F, n=40000)['mean']
    assert floor_40k < 0.6 * floor_4k
    shifted = chamfer(V + np.array([2.0, 0, 0]), F, V, F, n=40000)
    assert shifted['mean'] > floor_40k + 0.15       # a 2 mm shift is visible above the floor
    icp = chamfer(V + np.array([2.0, 0, 0]), F, V, F, n=40000, align=True)
    assert icp['mean'] < shifted['mean'] and icp['icp_shift'] == pytest.approx(2.0, abs=0.3)


def _brute_closest(points, tri, grid=120):
    """Distance from each point to one triangle by dense barycentric sampling (an upper bound of the true distance)."""
    u, v = np.meshgrid(np.linspace(0, 1, grid), np.linspace(0, 1, grid))
    keep = u + v <= 1
    u, v = u[keep], v[keep]
    samples = tri[0] + u[:, None] * (tri[1] - tri[0]) + v[:, None] * (tri[2] - tri[0])
    return np.array([np.linalg.norm(samples - p, axis=1).min() for p in points])


def test_closest_point_on_triangle_matches_dense_sampling_in_every_region():
    rng = np.random.default_rng(3)
    tri = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [2.0, 7.0, 1.0]])
    # points around the triangle: above the face, beside each edge, beyond each vertex
    pts = np.vstack([rng.uniform(-8, 18, (250, 3)), tri.mean(0) + [0, 0, 3.0], tri[0] - [3, 3, 1], tri[1] + [4, -2, 2], tri[2] + [-1, 4, 1]])
    a, b, c = (np.tile(tri[i], (len(pts), 1)) for i in range(3))
    q = closest_point_on_triangles(pts, a, b, c)
    exact = np.linalg.norm(pts - q, axis=1)
    dense = _brute_closest(pts, tri)
    assert (exact <= dense + 1e-9).all()                       # the exact distance never exceeds a sampled one
    assert (dense - exact).max() < 0.15                        # and the 120x120 sampling agrees with it
    # the returned point lies in the triangle's plane region: it is itself at zero distance from the triangle
    again = closest_point_on_triangles(q, a, b, c)
    assert np.linalg.norm(q - again, axis=1).max() < 1e-9


def test_point_to_surface_matches_full_search_and_has_no_sampling_floor():
    V, F = half_ellipsoid(130, 50, 60, n_u=40, n_v=20)
    rng = np.random.default_rng(4)
    pts = np.vstack([V[rng.choice(len(V), 200)] + rng.normal(0, 2.0, (200, 3)), rng.uniform(-80, 80, (100, 3))])
    d = point_to_surface(pts, V, F)
    tri = V[F]
    full = np.full(len(pts), np.inf)
    for t in tri:                                              # brute force over every triangle
        q = closest_point_on_triangles(pts, *(np.tile(t[i], (len(pts), 1)) for i in range(3)))
        full = np.minimum(full, np.linalg.norm(pts - q, axis=1))
    assert np.abs(d - full).max() < 1e-6
    # identical meshes: point-to-surface is zero up to rounding, the point-to-point floor is not
    r = chamfer(V, F, V, F, n=4000)
    assert r['p2s']['mean'] < 1e-6 < 0.1 < r['mean']
    assert noise_floor(V, F, n=4000)['mean'] == pytest.approx(r['mean'])
    # a rigidly shifted copy is recovered by ICP and the point-to-surface distance of the aligned pair is ~0
    shifted = chamfer(V + np.array([0.0, 3.0, 0.0]), F, V, F, n=20000)
    icp = chamfer(V + np.array([0.0, 3.0, 0.0]), F, V, F, n=20000, align=True)
    assert shifted['p2s']['mean'] > 0.3 and icp['p2s']['mean'] < 0.15 and icp['p2s']['mean'] < shifted['p2s']['mean']


def test_rigid_icp_recovers_pose_and_does_not_scale():
    rng = np.random.default_rng(0)
    V, F = half_ellipsoid(130, 50, 60, n_u=96, n_v=48)
    pts = V[rng.choice(len(V), 3000)]
    moved = rigid(pts, 4.0, (3.0, -2.0, 1.0))
    R, t, rms = rigid_icp(moved, pts)
    assert np.linalg.det(R) == pytest.approx(1.0) and rms < 1.0
    assert np.linalg.norm(moved @ R.T + t - pts, axis=1).mean() < 1.0


def test_evaluation_faces_cut_at_100_mm_and_drop_sole():
    V, F = make_foot(1.5, closed=True, leg=True)
    keep = evaluation_faces(V, F)
    assert V[keep].mean(1)[:, 2].max() <= 100.0
    assert len(keep) < len(F)
    cen = V[keep].mean(1)
    n = np.cross(V[keep][:, 1] - V[keep][:, 0], V[keep][:, 2] - V[keep][:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    assert not ((cen[:, 2] < 5.0) & (n[:, 2] < -0.7)).any()


@pytest.mark.parametrize('lift', [0.0, 2.0, 3.6, 5.0])
def test_infer_footedness_does_not_depend_on_height_above_floor(lift):
    """Foot3D scans hover 0.7-3.6 mm above z = 0. The spec-v1 near-floor band is on absolute z, so the arch check run on the raw
    coordinates flips for a lifted foot (seen on scans 0037, 0038, 0047: left feet labelled right); infer_footedness grounds a copy first."""
    Vo, Fo = make_foot(1.5, closed=False)
    Fo = Fo[Vo[Fo][:, :, 2].max(1) <= 150.0]
    for mirrored in (False, True):
        V, F = mirror_y(Vo, Fo) if mirrored else (Vo, Fo)
        assert infer_footedness(V + np.array([0.0, 0.0, lift]), F) == ('right' if mirrored else 'left')


def test_run_c3_eval_smoke(tmp_path):
    """Two fake scenes (one mirrored) with two fake 'methods': the runner must produce errors, stability, Chamfer, ranks."""
    Vo, Fo = make_foot(1.5, closed=False)
    Vc, Fc = make_foot(1.5, closed=True)
    keepo, keepc = Vo[Fo][:, :, 2].max(1) <= 150.0, Vc[Fc][:, :, 2].max(1) <= 150.0
    Fo, Fc = Fo[keepo], Fc[keepc]
    rng = np.random.default_rng(1)
    for k, sid in enumerate(['0035', '0036', '0037', '0038', '0039']):
        s = 0.95 + 0.03 * k
        V, F = Vo * s, Fo
        if k % 2:
            V, F = mirror_y(V, F)
        d = tmp_path / 'foot3d_mv' / sid
        d.mkdir(parents=True)
        write_obj(d / 'mesh.obj', V / 1000.0, F)
        for meth, amp in (('FOUND', 1.0), ('COLMAP', 3.0)):
            Vf, Ff = Vc * s * (1 + rng.normal(0, 0.003)), Fc
            if k % 2:
                Vf, Ff = mirror_y(Vf, Ff)
            Vf = Vf + rng.normal(0, amp / 4, Vf.shape)
            dm = tmp_path / 'paper_fits' / meth / sid
            dm.mkdir(parents=True)
            write_obj(dm / 'mesh.obj', Vf / 1000.0, Ff)
    spec = importlib.util.spec_from_file_location('run_c3_eval', ROOT / 'scripts' / 'run_c3_eval.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = [mod.process_scene((str(tmp_path), sid, ['FOUND', 'COLMAP'], False, 4000)) for sid in sorted(p.name for p in (tmp_path / 'foot3d_mv').iterdir())]
    text, res, pairs = mod.summarize(rows, ['FOUND', 'COLMAP'])
    assert rows[0]['footedness_inferred'] == 'left' and rows[1]['footedness_inferred'] == 'right'
    assert max(r['mirror_max_diff'] for r in rows) < 0.01
    assert set(res['errors']) == {'FOUND', 'COLMAP'} and res['pass_rate']['FOUND']['n'] == 5
    assert res['errors']['COLMAP']['FL']['mae'] > 0 and len(pairs) == 10
    assert 'all methods pooled' in res['rank_corr'] and 'all methods pooled [p2s]' in res['rank_corr']
    assert res['chamfer_floor']['p2s_mean'] < 1e-6 < res['chamfer_floor']['p2p_mean']
    assert set(res['chamfer']) == {'FOUND', 'COLMAP'} and res['chamfer']['COLMAP']['p2s_icp'] > 0


def test_run_c3_eval_split_tables_and_undefined_heel_height(tmp_path, monkeypatch):
    """Spec v2.3 / v2.4 reporting: stability and pass rates with and without split meshes, GT scans counted as unstable, and an undefined (NaN)
    HPH on a mesh without a heel prominence (a box) must not break the ranges, the tables or the JSON round trip."""
    from measurement import foot_measure
    toes = [(-34.0, 249.0, 9.5), (-17.0, 249.0, 9.5)] + list(TOES[2:])
    Vg, Fg = make_foot(1.5, closed=False, toe_smooth=8.0, toes=toes)
    Vf, Ff = make_foot(1.5, closed=True, toe_smooth=8.0, toes=toes)
    Vb, Fb = box(250.0, 100.0, 60.0)
    scenes = {'S1': (Vg, Fg, Vf + np.array([0.0, 0.0, 0.0]), Ff), 'S2': (Vb, Fb, Vb * 1.01, Fb)}
    for sid, (V, F, Vm, Fm) in scenes.items():
        (tmp_path / 'foot3d_mv' / sid).mkdir(parents=True)
        write_obj(tmp_path / 'foot3d_mv' / sid / 'mesh.obj', V / 1000.0, F)
        (tmp_path / 'paper_fits' / 'FOUND' / sid).mkdir(parents=True)
        write_obj(tmp_path / 'paper_fits' / 'FOUND' / sid / 'mesh.obj', Vm / 1000.0, Fm)
    real = foot_measure._toe2_window

    def split_window(s, m, base, m1, fw, p):
        i, edge, split = real(s, m, base, m1, fw, p)
        return i, edge, bool(split or fw < 98.0)          # the foot (FW 94 mm) gets a split second toe, the box (FW 100 mm) does not
    monkeypatch.setattr(foot_measure, '_toe2_window', split_window)
    spec = importlib.util.spec_from_file_location('run_c3_eval', ROOT / 'scripts' / 'run_c3_eval.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, 'VARIANTS', mod.VARIANTS[:3])
    monkeypatch.setattr(mod, 'CONSTANT_SENSITIVITY', mod.CONSTANT_SENSITIVITY[:2])
    rows = [mod.process_scene((str(tmp_path), sid, ['FOUND'], True, 2000)) for sid in ('S1', 'S2')]
    assert 'toe2_split' in rows[0]['GT_info']['flags'] and 'toe2_split' not in rows[1]['GT_info']['flags']
    assert rows[1]['GT']['HPH'] != rows[1]['GT']['HPH']                          # NaN: the box has no heel prominence
    assert np.isnan(rows[1]['GT_info']['stability_range_mm']['HPH']) and np.isfinite(rows[1]['GT_info']['stability_range_mm']['FL'])
    assert len(rows[0]['GT_info']['stability_split']) == 3 and all(rows[0]['GT_info']['stability_split'])
    text, res, pairs = mod.summarize(rows, ['FOUND'], mod.VARIANTS)
    sp = res['stability_split']['GT']
    assert sp['n'] == 2 and sp['n_split'] == 1 and sp['split_scenes'] == ['S1'] and sp['FL_no_split']['n'] == 1 and sp['FL_all']['n'] == 2
    assert res['pass_rate']['FOUND']['n'] == 2
    assert res['pass_rate_nosplit']['FOUND']['n'] == 1 and res['pass_rate_nosplit']['FOUND']['excluded'] == ['S1']
    assert 'S1' in res['gt_unstable_scenes'] and res['pass_rate_gt_stable']['FOUND']['excluded'] == ['S1']
    assert res['v21']['GT']['band_open'] == 1 and res['v21']['GT']['hph_defined'] == 1
    assert 'with and without split meshes' in text and 'Split meshes: ' in text
    # second convention: the sizes counted from each mesh's own plantar contact; the box has no HPH, so it drops out of that column only
    c = res['contact']['FOUND']
    assert c['IG']['floor']['n'] == 2 and c['IG']['contact']['n'] == 2 and c['HPH']['contact']['n'] <= 1 and 'contact' in text
    zc = rows[0]['FOUND_info']['floor_offset']
    assert rows[0]['FOUND_info']['sizes_contact']['IH'] == pytest.approx(rows[0]['FOUND']['IH'] - zc, abs=0.05)
    import json
    json.loads(json.dumps(res).replace('NaN', 'null'))                          # the summary is serialisable
