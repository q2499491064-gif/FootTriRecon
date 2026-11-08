"""Sock-lattice shoe (style of the photopolymer sample shoe): Lloyd relaxation of the seeds and the perforated Voronoi skin."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("skimage")

from scipy.spatial import cKDTree  # noqa: E402

from shoe_cavity.printable.lattice_shoe import poisson_points  # noqa: E402
from shoe_cavity.printable.sock_lattice import lloyd, skin_web, strut_foam  # noqa: E402
from shoe_cavity.printable.voxel import Grid  # noqa: E402


def _nn_cv(S):
    d, _ = cKDTree(S).query(S, k=2)
    return d[:, 1].std() / d[:, 1].mean()


def test_lloyd_evens_out_surface_cells_and_keeps_them_on_the_surface():
    rng = np.random.default_rng(0)
    cand = np.c_[rng.uniform(0, 60, (20000, 2)), np.zeros(20000)]
    r = lambda P: np.full(len(P), 5.0)  # noqa: E731
    S0 = poisson_points(cand, r(cand), rng)
    S1 = lloyd(S0, cand, r, 2, iters=6)
    assert len(S1) == len(S0)
    assert np.all(S1[:, 2] == 0.0)  # snapped back onto the sample points
    assert _nn_cv(S1) < _nn_cv(S0)


def test_lloyd_keeps_a_density_gradient():
    rng = np.random.default_rng(1)
    cand = np.c_[rng.uniform(0, 80, (30000, 2)), np.zeros(30000)]
    r = lambda P: np.interp(P[:, 0], [0, 80], [4.0, 8.0])  # noqa: E731
    S = lloyd(poisson_points(cand, r(cand), rng), cand, r, 2, iters=6)
    assert (S[:, 0] < 40).sum() > 1.5 * (S[:, 0] >= 40).sum()


def _slab_frame(h=0.4):
    g = Grid.from_bounds((0.0, 0.0, -2.0), (40.0, 40.0, 2.0), h)
    return SimpleNamespace(grid=g, X=g.X(), Y=g.Y(), Z=g.Z())


def test_skin_web_opens_holes_at_the_seeds_and_keeps_walls_between_them():
    fr = _slab_frame()
    skin = (np.abs(fr.Z) - 1.0) + 0 * fr.X + 0 * fr.Y  # slab |z| < 1
    xs = np.arange(4.0, 40.0, 6.0)
    S = np.array([(x + 3.0 * (j % 2), y, 0.0) for j, y in enumerate(np.arange(4.0, 40.0, 5.2)) for x in xs])
    out = skin_web(fr, skin.astype(np.float32), S, np.full(len(S), 1.6), fillet=0.6)
    g = fr.grid
    k0 = int(round((0.0 - g.origin[2]) / g.h))
    i, j = np.rint((S[10, :2] - g.origin[:2]) / g.h).astype(int)
    assert out[i, j, k0] > 0  # a hole at a seed
    m = (out[:, :, k0] < 0).mean()
    assert 0.15 < m < 0.6  # walls, not a solid sheet and not nothing
    assert np.all(out[:, :, 0] > 0)  # nothing outside the slab


def test_strut_foam_struts_have_about_the_requested_radius():
    g = Grid.from_bounds((0.0, 0.0, 0.0), (30.0, 30.0, 30.0), 0.3)
    fr = SimpleNamespace(grid=g)
    rng = np.random.default_rng(2)
    S = poisson_points(rng.uniform(0, 30, (20000, 3)), np.full(20000, 7.0), rng)
    region = np.full(g.shape, -1.0, np.float32)
    foam = strut_foam(SimpleNamespace(fr=fr), SimpleNamespace(sole=S), region, 1.0)
    rho = (foam < 0).mean()
    lam = len(S) / 30.0 ** 3
    rho_model = np.pi * 1.0 ** 2 * 5.83 * lam ** (2 / 3)
    assert 0.4 * rho_model < rho < 2.5 * rho_model  # order of the Meijering estimate used for the strut radius
