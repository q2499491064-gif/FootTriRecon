"""Truth of the four measuring planes of the B4 height measurement on a scan: for IG (u = 0.50), D (u = 0.553), BG (ball) and IG_GB (oblique) the section
width W, height H (z of the highest point), in-plane height H' = H / cos(tilt), girth G, shape index s = G / (2 (W + H')), the radius of the top arc
and the heights of the widest medial / lateral points, all by the rules of the specification v2.4 (`measure_foot`)."""
import numpy as np

from .foot_measure import DEFAULTS, plane_section, section_on_plane

PLANES = ('IG', 'D', 'BG', 'IG_GB')


def plane_frame(plane):
    n = np.asarray(plane['normal'], float)
    n = n / np.linalg.norm(n)
    h = np.cross([0.0, 0.0, 1.0], n)
    h /= np.linalg.norm(h)
    ew = np.cross(n, h)
    ew /= np.linalg.norm(ew)
    if ew[2] < 0:
        ew = -ew
    return h, ew, float(ew[2])


def planes_of(m):
    """The four planes of a `measure_foot` result (origin, normal)."""
    ax = np.array(m['axis']['direction'])
    pt = np.array(m['landmarks']['pternion'])
    s0 = float(pt[:2] @ ax)
    L = m['FL']
    return dict(IG=m['planes']['50'], BG=m['planes']['ball'], IG_GB=m['planes']['ig_gb'],
                D=dict(origin=[*(ax * (s0 + 0.553 * L)), 0.0], normal=[ax[0], ax[1], 0.0]))


def widest_heights(Vc, F, plane, medial_dir, p=DEFAULTS, z_max=None):
    """Heights (in-plane w) of the medial and lateral extreme points of the section outline (points with z >= width_z_min, and z <= z_max when given): the
    median height of the outline points within 0.5 mm of the extreme."""
    h, ew, ewz = plane_frame(plane)
    o = np.asarray(plane['origin'], float)
    segs = plane_section(Vc, F, o, np.asarray(plane['normal'], float))
    if len(segs) == 0:
        return None
    pts = segs.reshape(-1, 3)
    pts = pts[pts[:, 2] <= 0.5 * 400.0]
    l = (pts - o) @ h
    z = np.clip(pts[:, 2], 0.0, None)
    up = z >= p['width_z_min']
    if z_max is not None:
        up &= z <= z_max
    if not up.any():
        return None
    lm, wm = l[up], z[up] / ewz
    out = {}
    for name, sgn in (('medial', medial_dir), ('lateral', -medial_dir)):
        ext = (sgn * lm).max()
        near = (sgn * lm) >= ext - 0.5
        out[name] = dict(l=float(sgn * ext), w=float(np.median(wm[near])))
    return out


def plane_truths(V, F, m, p=None):
    """Truth of the four planes on the mesh (V, F) measured as `m` (a `measure_foot` result on the same mesh)."""
    p = dict(DEFAULTS, **(p or {}))
    L = m['FL']
    z_sec = max(m['qc']['floor_offset'], 0.0)
    Vc = np.asarray(V, float).copy()
    Vc[:, 2] = np.clip(Vc[:, 2], 0.0, None)
    ax = np.array(m['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    out = {}
    for name, pl in planes_of(m).items():
        sm = section_on_plane(V, F, pl, L, z_ref=z_sec)
        h, ew, ewz = plane_frame(pl)
        mdir = 1 if (m['medial_sign'] * float(h @ np.array([perp[0], perp[1], 0.0]))) > 0 else -1
        wh = widest_heights(Vc, F, pl, mdir, p)
        Hp = sm['height'] / ewz
        e = dict(W=sm['width'], H=sm['height'], Hp=Hp, ewz=ewz, tilt_deg=float(np.degrees(np.arccos(ewz))), G=sm['girth'], s=sm['shape_index'], R_top=sm['R_top'], medial_dir=mdir)
        if wh:
            e.update(h_med=wh['medial']['w'], h_lat=wh['lateral']['w'], rho_med=wh['medial']['w'] / Hp, rho_lat=wh['lateral']['w'] / Hp,
                     l_medial=wh['medial']['l'], l_lateral=wh['lateral']['l'])
        out[name] = e
    out['H_D'] = float(m['landmarks']['tarsal_top'][2])
    return out


def heel_truth(V, F, m, p=None):
    """Truth of the heel width HW of `measure_foot` (m): width of the section at u = 0.16 over 1 mm <= z <= 25 mm (`heel_width_zmax`), the medial / lateral
    extremes l and the heights where they lie, and the width profile W(z) of the section (z = 1, 3, ..., 25)."""
    p = dict(DEFAULTS, **(p or {}))
    L = m['FL']
    z_sec = max(m['qc']['floor_offset'], 0.0)
    pl = m['planes']['heel']
    zmax = p['heel_width_zmax']
    sm = section_on_plane(V, F, pl, L, z_ref=z_sec, width_zmax=zmax)
    Vc = np.asarray(V, float).copy()
    Vc[:, 2] = np.clip(Vc[:, 2], 0.0, None)
    h, ew, ewz = plane_frame(pl)
    ax = np.array(m['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    mdir = 1 if (m['medial_sign'] * float(h @ np.array([perp[0], perp[1], 0.0]))) > 0 else -1
    wh = widest_heights(Vc, F, pl, mdir, p, z_max=zmax)
    out = dict(W=sm['width'], medial_dir=mdir, z_max=zmax)
    if wh:
        out.update(h_med=wh['medial']['w'], h_lat=wh['lateral']['w'], l_medial=wh['medial']['l'], l_lateral=wh['lateral']['l'])
    segs = plane_section(Vc, F, np.asarray(pl['origin'], float), np.asarray(pl['normal'], float))
    if len(segs):
        pts = segs.reshape(-1, 3)
        l = (pts - np.asarray(pl['origin'], float)) @ h
        z = pts[:, 2]
        prof = {}
        for zc in np.arange(1.0, zmax + 1e-9, 2.0):
            sel = np.abs(z - zc) <= 1.0
            prof[float(zc)] = float(np.ptp(l[sel])) if sel.sum() >= 2 else None
        out['profile'] = prof
    return out
