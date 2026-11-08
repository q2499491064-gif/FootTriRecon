"""G-tier synthetic A4 benchmark: render regressions found in the cloud dry run and a two-sample end-to-end run."""
import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

pytest.importorskip('skimage')

from measurement.synthetic_foot import make_foot, write_obj  # noqa: E402
from synthetic_benchmark import check_sample, generate  # noqa: E402
from synthetic_benchmark.feet import leg_extension  # noqa: E402
from synthetic_benchmark.render import outer_contour, raster_mask, sample_silhouette, silhouette_edges  # noqa: E402

CAM = dict(K=[[1500.0, 0, 500.0], [0, 1500.0, 500.0], [0, 0, 1]], dist=[0.0, 0, 0, 0, 0], image_size=[1000, 1000],
           R=np.eye(3).tolist(), t=[0.0, 0.0, 0.0])


def uv_sphere(r, c, n_u=96, n_v=48):
    vs = np.linspace(0, np.pi, n_v + 1)
    us = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    V = [[c[0], c[1], c[2] - r]] + [[c[0] + r * np.sin(v) * np.cos(u), c[1] + r * np.sin(v) * np.sin(u), c[2] - r * np.cos(v)]
                                    for v in vs[1:-1] for u in us] + [[c[0], c[1], c[2] + r]]
    F = [[0, 1 + (j + 1) % n_u, 1 + j] for j in range(n_u)]
    for i in range(n_v - 2):
        for j in range(n_u):
            a, b = 1 + i * n_u + j, 1 + i * n_u + (j + 1) % n_u
            c2, d = 1 + (i + 1) * n_u + j, 1 + (i + 1) * n_u + (j + 1) % n_u
            F += [[a, b, d], [a, d, c2]]
    top = len(V) - 1
    F += [[1 + (n_v - 2) * n_u + j, 1 + (n_v - 2) * n_u + (j + 1) % n_u, top] for j in range(n_u)]
    return np.array(V), np.array(F)


def test_sphere_mask_radius_and_silhouette_attribution():
    r, d = 50.0, 300.0
    V, F = uv_sphere(r, (0, 0, d))
    m = raster_mask(V, F, CAM)
    assert np.sqrt((m > 0).sum() / np.pi) == pytest.approx(1500.0 * r / np.sqrt(d * d - r * r), abs=1.5)
    uvs, _ = sample_silhouette(V, silhouette_edges(V, F, CAM), CAM)
    dist, _ = cKDTree(uvs).query(outer_contour(m))
    assert np.percentile(dist, 95) < 1.0   # nearest silhouette *vertex* gave 4-7 px; the spec asks < 2 px


def test_cylinder_crossing_the_camera_plane_is_rendered():
    n = 48
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[100 + 30 * np.cos(th), 30 * np.sin(th)]
    V = np.vstack([np.c_[ring, np.full(n, -200.0)], np.c_[ring, np.full(n, 800.0)]])
    F = np.array([t for i in range(n) for t in ([i, (i + 1) % n, n + (i + 1) % n], [i, n + (i + 1) % n, n + i])])
    m = raster_mask(V, F, CAM)
    assert m[500, 930] > 0 and m[500, 500] == 0   # the original code dropped every triangle with a vertex behind the camera


def test_leg_proxy_edges_and_height():
    Vf = np.array([[0, 0, 0], [60, 0, 0], [60, 60, 0], [0, 60, 0]], float)
    top = np.array([[30 + 25 * np.cos(a), 30 + 25 * np.sin(a), 150.0] for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)])
    scan = np.vstack([Vf, top, top - np.array([0, 0, 40.0])])
    V, F = leg_extension(scan, height=420.0)
    longest = max(np.linalg.norm(V[F[:, i]] - V[F[:, (i + 1) % 3]], axis=1).max() for i in range(3))
    assert longest < 26.0                       # long triangles would be drawn straight under radial distortion
    assert V[:, 2].max() == pytest.approx(420.0, abs=1.0)


def test_generate_two_samples_end_to_end(tmp_path):
    V, F = make_foot(1.5, closed=False)
    F = F[V[F][:, :, 2].max(1) <= 150.0]          # open sole, shin cut like a Foot3D scan
    d = tmp_path / 'data' / 'foot3d_mv' / '0035'
    d.mkdir(parents=True)
    write_obj(d / 'mesh.obj', V / 1000.0, F)
    out = tmp_path / 'out'
    generate.main(['--data', str(tmp_path / 'data'), '--out', str(out), '--n-per-foot', '2', '--seed', '0', '--sids', '0035'])
    index = json.load(open(out / 'index.json'))
    assert len(index) == 2 and all(0.0 < s['leg_top_mm'] < 480.0 for s in index)
    for s in index:
        ok, rep, meas = check_sample.check(str(out / s['name']))
        assert ok, rep
        assert all(r['attribution_px_p95'] < 2.0 for r in rep.values())
        assert meas['FL'] > 200
