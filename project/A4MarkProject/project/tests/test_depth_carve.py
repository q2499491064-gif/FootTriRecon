import numpy as np
import pytest

from direct_measure.depth_carve import (CarvedHull, Occluder, block_min, contour_generator, correlated_noise, render_depth, sample_surface, vertex_normals)
from direct_measure.geometry import Camera


def ellipsoid(axes=(30.0, 20.0, 15.0), centre=(0.0, 0.0, 20.0), nu=48, nv=24):
    """Closed UV ellipsoid mesh (mm), outward winding."""
    th = np.linspace(0, np.pi, nv + 1)
    ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    V = [np.array([0, 0, axes[2]])]
    for t in th[1:-1]:
        for p in ph:
            V.append([axes[0] * np.sin(t) * np.cos(p), axes[1] * np.sin(t) * np.sin(p), axes[2] * np.cos(t)])
    V.append([0, 0, -axes[2]])
    V = np.array(V) + np.asarray(centre)
    F = []
    n_ring = nv - 1
    for p in range(nu):
        F.append([0, 1 + p, 1 + (p + 1) % nu])
    for r in range(n_ring - 1):
        for p in range(nu):
            a, b = 1 + r * nu + p, 1 + r * nu + (p + 1) % nu
            c, d = a + nu, b + nu
            F += [[a, c, b], [b, c, d]]
    last = len(V) - 1
    for p in range(nu):
        F.append([last, 1 + (n_ring - 1) * nu + (p + 1) % nu, 1 + (n_ring - 1) * nu + p])
    return V, np.array(F)


def look_at(centre, target, f=900.0, size=(480, 640)):
    z = np.asarray(target, float) - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    K = np.array([[f, 0, size[0] / 2.0], [0, f, size[1] / 2.0], [0, 0, 1.0]])
    return Camera(K, np.zeros(5), R, -R @ np.asarray(centre, float), size)


def cams3(target=(0, 0, 20)):
    return [look_at(np.array(c, float), target) for c in ((400, 0, 300), (-200, 350, 280), (-150, -380, 350))]


def silhouette(V, F, cam):
    import cv2
    uv, d = cam.project(V)
    m = np.zeros((cam.size[1], cam.size[0]), np.uint8)
    for t in np.round(uv[F] * 16).astype(np.int32):
        cv2.fillConvexPoly(m, t, 255, lineType=cv2.LINE_8, shift=4)
    return m


def test_vertex_normals_outward():
    V, F = ellipsoid()
    N = vertex_normals(V, F)
    assert (np.einsum('ij,ij->i', N, V - V.mean(0)) > 0).all()
    N2 = vertex_normals(V, F[:, ::-1])      # reversed winding is repaired from the top vertex
    assert (np.einsum('ij,ij->i', N2, V - V.mean(0)) > 0).all()


def test_render_depth_sphere_centre():
    V, F = ellipsoid((20, 20, 20), nu=64, nv=32)
    cam = look_at(np.array([300.0, 0, 20]), (0, 0, 20))
    D = render_depth(V, F, cam)
    c = D[320, 240]
    assert abs(c - (300 - 20)) < 0.3
    assert np.isinf(D[0, 0])
    D4 = render_depth(V, F, cam, ss=4)
    assert D4.shape == (2560, 1920)
    Dm = block_min(D4, 4)
    assert Dm.shape == D.shape and (Dm[np.isfinite(D)] <= D[np.isfinite(D)] + 1e-3).mean() > 0.99


def test_occluder_front_back():
    V, F = ellipsoid((20, 20, 20), nu=64, nv=32)
    cam = look_at(np.array([300.0, 0, 20]), (0, 0, 20))
    oc = Occluder(V, F, cam)
    P = np.array([[20.0, 0, 20], [-20.0, 0, 20], [14.142, 0, 34.142]])
    vis = oc.visible(P)
    assert vis.tolist() == [True, False, True]
    tf, tp = oc.first_hit(np.array([[20.0, 0, 20], [-20.0, 0, 20]]))
    assert abs(tf[0] - tp[0]) < 0.3 and abs(tf[1] - (tp[1] - 40)) < 0.5


def test_contour_generator_is_tangent_set_of_sphere():
    R = 20.0
    V, F = ellipsoid((R, R, R), nu=96, nv=48)
    N = vertex_normals(V, F)
    cam = look_at(np.array([300.0, 0, 20]), (0, 0, 20))
    G = contour_generator(V, F, N, cam)
    c = cam.centre
    rel = G - np.array([0, 0, 20.0])
    assert len(G) > 40
    # tangency of the sphere: x . (c - x) = 0 for x relative to the centre
    assert np.abs(np.einsum('ij,ij->i', rel, (c - np.array([0, 0, 20.0])) - rel)).max() < 0.05 * R * 300


def test_sample_surface_spacing():
    V = np.array([[0.0, 0, 0], [10, 0, 0], [0, 10, 0]])
    S = sample_surface(V, np.array([[0, 1, 2]]), 1.0)
    assert len(S) == 136      # longest edge 14.1 mm -> 15 parts: (15+1)(15+2)/2 lattice points
    assert np.isclose(S[:, 0].max(), 10) and np.isclose(S[:, 1].max(), 10)


def test_carved_hull_contains_object_and_is_smaller():
    V, F = ellipsoid((30, 20, 15), nu=64, nv=32)
    cams = cams3()
    masks = [silhouette(V, F, c) for c in cams]
    from direct_measure.hull import VisualHull
    hull = VisualHull(cams, masks)
    D1 = [render_depth(V, F, c, ss=1) for c in cams]
    Dm = [block_min(render_depth(V, F, c, ss=4), 4) for c in cams]
    g = np.stack(np.meshgrid(np.arange(-45, 45.1, 1.5), np.arange(-45, 45.1, 1.5), np.arange(0, 60.1, 1.5), indexing='ij'), -1).reshape(-1, 3)
    n_hull = hull.inside(g).sum()
    carved = CarvedHull(cams, masks, Dm, tau=1.0)
    n_carved = carved.inside(g).sum()
    assert n_carved < n_hull
    # the conservative carving never removes a point of the object (interior points of the ellipsoid)
    q = (g - np.array([0, 0, 20.0])) / np.array([30, 20, 15])
    obj = (q ** 2).sum(1) < 0.98
    assert carved.inside(g)[obj].all()
    # the carved set is still inside the hull
    assert (carved.inside(g) <= hull.inside(g)).all()
    # pixel-centre depth carves at least as much as the footprint minimum
    assert CarvedHull(cams, masks, D1, tau=1.0).inside(g).sum() <= n_carved


def test_correlated_noise_unit_variance():
    n = correlated_noise((200, 300), 10.0, np.random.default_rng(1))
    assert abs(n.std() - 1.0) < 1e-5
    a = (n[:, 1:] * n[:, :-1]).mean()
    assert a > 0.9      # neighbouring pixels are strongly correlated
