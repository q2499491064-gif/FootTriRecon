"""Analytic unit cases from 尺寸算法规格书.md section 9 (spec-v2). T7 needs a Foot3D scan.

Run: python -I test_spec_cases.py   (numpy + scipy only)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from foot_measure import DEFAULTS, measure_foot, resample_points, section_metrics  # noqa: E402

KEYS = ['FL', 'FW', 'BG', 'IG', 'IH', 'HW']


def box(lx, ly, lz):
    x, y = lx / 2, ly / 2
    V = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0],
                  [-x, -y, lz], [x, -y, lz], [x, y, lz], [-x, y, lz]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return V, F


def half_ellipsoid(a, b, c, n_u=120, n_v=60, closed=True):
    us = np.linspace(0, 2 * np.pi, n_u, endpoint=False)
    vs = np.linspace(0, np.pi / 2, n_v)  # 0 = equator (z=0), pi/2 = top
    V = [[a * np.cos(v) * np.cos(u), b * np.cos(v) * np.sin(u), c * np.sin(v)] for v in vs[:-1] for u in us]
    V.append([0, 0, c])
    V = np.array(V)
    F = []
    for i in range(n_v - 2):
        for j in range(n_u):
            a0, a1 = i * n_u + j, i * n_u + (j + 1) % n_u
            b0, b1 = (i + 1) * n_u + j, (i + 1) * n_u + (j + 1) % n_u
            F += [[a0, a1, b1], [a0, b1, b0]]
    top = len(V) - 1
    for j in range(n_u):
        F.append([(n_v - 2) * n_u + j, (n_v - 2) * n_u + (j + 1) % n_u, top])
    if closed:
        V = np.vstack([V, [0, 0, 0]])
        ctr = len(V) - 1
        for j in range(n_u):
            F.append([ctr, (j + 1) % n_u, j])
    return V, np.array(F)


def prism(poly_yz, x0=-125.0, x1=125.0):
    """Closed prism along x with a convex cross-section polygon (y, z), counter-clockwise."""
    k = len(poly_yz)
    V = np.array([[x, y, z] for x in (x0, x1) for y, z in poly_yz], float)
    F = []
    for i in range(k):
        j = (i + 1) % k
        F += [[i, j, k + j], [i, k + j, k + i]]
    for i in range(1, k - 1):
        F += [[0, i + 1, i], [k, k + i, k + i + 1]]
    return V, np.array(F)


def ellipse_arc_half(b, c, n=200000):
    t = np.linspace(0, np.pi, n)
    pts = np.c_[b * np.cos(t), c * np.sin(t)]
    return np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()


def check(name, got, exp, tol):
    ok = abs(got - exp) <= tol
    print(f'{"PASS" if ok else "FAIL"} {name}: got {got:.3f}, expected {exp:.3f} (tol {tol})')
    return ok


def main():
    ok = True
    # T1: box section girth via the section routine directly (the box has no toes/heel)
    V, F = box(250, 100, 60)
    sec = section_metrics(V, F, np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 250, DEFAULTS, [], 't1')
    ok &= check('T1 box mid-section girth', sec['girth'], 320.0, 0.01)
    ok &= check('T1 box mid-section height', sec['height'], 60.0, 0.01)
    # T2/T3: half ellipsoid, closed vs open, mid-section girth = half-ellipse arc + floor chord
    exp = ellipse_arc_half(50, 60) + 100
    for closed in (True, False):
        V, F = half_ellipsoid(130, 50, 60, closed=closed)
        sec = section_metrics(V, F, np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), 260, DEFAULTS, [], 't2')
        ok &= check(f'T{"2" if closed else "3"} ellipsoid mid girth ({"closed" if closed else "open"})', sec['girth'], exp, 1.0)
    # T2: a toe-less shape has no second toe, so the axis comes from the fallback and is arbitrary; FL must equal
    # the ellipsoid's extent along the reported axis
    V, F = half_ellipsoid(130, 50, 60)
    base = measure_foot(V, F, footedness='left')
    dx, dy = base['axis']['direction']
    ok &= check('T2 FL = extent along the reported axis', base['FL'], 2 * np.sqrt(130 ** 2 * dx ** 2 + 50 ** 2 * dy ** 2), 0.3)
    ok &= check('T2 second toe from the anatomical window', float(base['qc']['toe2_method'] == 'window'), 1.0, 0)
    # T4: rigid invariance
    R = np.array([[np.cos(0.65), -np.sin(0.65), 0], [np.sin(0.65), np.cos(0.65), 0], [0, 0, 1]])
    moved = measure_foot(V @ R.T + np.array([50, -20, 0]), F, footedness='left')
    ok &= check('T4 rigid invariance, max over sizes', max(abs(moved[k] - base[k]) for k in KEYS), 0.0, 0.01)
    # T6: a mesh sunk 5 mm into the scene floor. Classification bands follow the plantar contact, so FL and FW
    # do not move; heights and girths are measured against the floor as given (the sunk part is cut off)
    low = measure_foot(V - np.array([0, 0, 5.0]), F, footedness='left')
    ok &= check('T6 floor_offset (contact height)', low['qc']['floor_offset'], -5.0, 0.05)
    ok &= check('T6 max_penetration', low['qc']['max_penetration'], 5.0, 1e-6)
    ok &= check('T6 FL, FW unchanged', max(abs(low[k] - base[k]) for k in ('FL', 'FW')), 0.0, 0.01)
    ok &= check('T6 IH lower by the sink depth', base['IH'] - low['IH'], 5.0, 0.05)
    # spec 8.2: lifting the mesh 2 mm moves neither FL nor FW
    up = measure_foot(V + np.array([0, 0, 2.0]), F, footedness='left')
    ok &= check('8.2 FL, FW under +2 mm lift', max(abs(up[k] - base[k]) for k in ('FL', 'FW')), 0.0, 0.01)
    # T7-like mirror invariance on the ellipsoid
    mir = measure_foot(V * np.array([1.0, -1.0, 1.0]), F[:, ::-1], footedness='right')
    ok &= check('mirror invariance, max over sizes', max(abs(mir[k] - base[k]) for k in KEYS), 0.0, 0.01)
    # T10 (v2.1): oblique plane containing the floor line x = 0 and tilted 30 deg forward; in-plane height 60 / cos 30
    Vb, Fb = box(250, 100, 60)
    c30, s30 = np.cos(np.radians(30)), np.sin(np.radians(30))
    sec = section_metrics(Vb, Fb, np.zeros(3), np.array([c30, 0.0, -s30]), 250, DEFAULTS, [], 't10')
    ok &= check('T10 oblique box girth (in-plane coordinates)', sec['girth'], 2 * (100 + 60 / c30), 0.01)
    ok &= check('T10 oblique box height (scene z)', sec['height'], 60.0, 0.01)
    # T11 (v2.1): taut tape bridges a raised arch; only contact points (z <= 4 mm) are projected onto the floor
    Va, Fa = prism([(-50, 0), (0, 0), (50, 15), (50, 60), (-50, 60)])
    sec = section_metrics(Va, Fa, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't11')
    ok &= check('T11 arch bridged by the tape', sec['girth'], 50 + np.hypot(50, 15) + 45 + 100 + 60, 0.01)
    # T12 (v2.2): the same section counted as midfoot (u = 0.5) bridges; counted as forefoot (u = 0.8, load-bearing
    # zone) every point is projected onto the floor, as for an open scan whose sole is missing there
    mid = (np.array([1.0, 0.0]), -125.0, 250.0, 0.25, 0.60)
    fore = (np.array([1.0, 0.0]), -200.0, 250.0, 0.25, 0.60)
    sec = section_metrics(Va, Fa, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't12', load_zone=mid)
    ok &= check('T12 midfoot zone bridges', sec['girth'], 50 + np.hypot(50, 15) + 45 + 100 + 60, 0.01)
    sec = section_metrics(Va, Fa, np.zeros(3), np.array([1.0, 0, 0]), 250, DEFAULTS, [], 't12', load_zone=fore)
    ok &= check('T12 forefoot zone projects all points', sec['girth'], 320.0, 0.01)
    # v2.1 outputs exist and planes are returned for use on a co-registered last
    ok &= check('v2.1 outputs present', float(all(np.isfinite(base[k]) for k in ('IG_GB', 'TH', 'BH', 'HPH'))), 1.0, 0)
    ok &= check('v2.1 planes returned', float(all(t in base['planes'] for t in ('ball', 'ig_gb', '50', 'heel', 'th'))), 1.0, 0)
    # T9: resampling keeps every vertex and leaves no surface point farther than h from a sample
    Vb, Fb = box(250, 100, 60)
    Pb = resample_points(Vb, Fb, 1.0)
    ok &= check('T9 vertices kept', float(all((np.abs(Pb - v).sum(1) < 1e-9).any() for v in Vb)), 1.0, 0)
    rng = np.random.default_rng(0)
    tri = Vb[Fb[rng.integers(0, len(Fb), 2000)]]
    w = rng.dirichlet(np.ones(3), 2000)
    q = np.einsum('nk,nkd->nd', w, tri)
    gap = max(np.min(np.linalg.norm(Pb[None, :, :] - qq[None, None, :], axis=2)) for qq in q[:200])
    ok &= check('T9 max gap to nearest sample (<= h)', gap, 0.5, 0.5)
    print('ALL PASS' if ok else 'SOME FAILED')


if __name__ == '__main__':
    main()
