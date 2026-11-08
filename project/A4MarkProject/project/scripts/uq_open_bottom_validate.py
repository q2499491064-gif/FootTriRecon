"""Validation of the open-bottom girth rule of the specification v2.5 (section 6.2a, definitive version; section 15, v2.5 increment items 5-7).

The closed UQ scans (simplified meshes of `UQ_foot/`, qc_ok, one loading) are opened three ways:
  O1  the faces that look down (n_z < -0.5) are deleted, nothing added;
  O2  O1, and the lower rim of the inner half (medial side of the foot axis) of the arch zone (u in [0.25, 0.65]) is extended vertically down to the contact plane z = 0
      (the arch filled down to the floor, as a multi-view reconstruction that cannot see below the arch fills it);
  O3  everything below z_c + 3 mm is cut away (horizontal cut, triangles clipped).
`@t` variants use the deletion threshold n_z < t instead of -0.5 (nearer to -1: only the flat sole goes, the rim stays near the floor as in the Foot3D Multiview GT meshes).
On the planes of the closed scan (BG, IG, D = u 0.553, IG_GB) the girth of the closed mesh, of each variant by the rule of v2.4 (`section_metrics`) and by the rule of v2.5
(`section_girth_v25`; v2.4 = its `girth_rim`) are compared, at the contact bands z_footprint 0.5 / 4 / 8 mm (same value on both sides).  The sections are split into those where the rule
deleted points (`girth_open_arch_rule`) and the others.  Also reported: the opening detection, the arch-rim heights of the closed scans (the constants z_arch; mBW against fBW), the flat-foot
deletions (the inner arch of the closed mesh touches the floor), sigma_open, and the 14 Foot3D Multiview GT meshes (bottom-open as scanned): v2.5 - v2.4 and the UQ-fit bias before and after.

    python scripts/uq_open_bottom_validate.py --data <FootTriRecon-data> --out <dir> [--loading fBW] [--workers 2] [--limit N]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.spatial import ConvexHull  # noqa: E402
from measurement.foot_measure import DEFAULTS, measure_foot, plane_section, section_metrics  # noqa: E402
from measurement.objio import load_obj  # noqa: E402
from measurement.open_section import (OPEN_DEFAULTS, _walk_curtain, boundary_components, chain_segments, detect_open_bottom, section_girth_v25)  # noqa: E402
from measurement.section_truth import plane_frame, planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_iggb_diag import hull_girth, section_points  # noqa: E402

PLANES = ('BG', 'IG', 'D', 'IG_GB')
FPS = (0.5, 4.0, 8.0)
NZ_EXTRA = (-0.9, -0.95, -0.98)       # n_z thresholds closer to the Multiview GT meshes (rim at the floor +- 1 mm)
ARCH_ZONE = (0.25, 0.65)               # u range of the vertical walls of O2 (construction of the test openings, not part of the rule)
ARCH_PLANES = ('IG', 'D', 'IG_GB')


# ---------------------------------------------------------------------------------------------------------------------------------------------------- opening a closed mesh

def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def make_o1(V, F, nz=-0.5):
    return V, F[face_normals(V, F)[:, 2] >= nz]


def rim_edges(F, nv):
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    _, inv, cnt = np.unique(e[:, 0].astype(np.int64) * nv + e[:, 1], return_inverse=True, return_counts=True)
    return np.unique(e[cnt[inv] == 1], axis=0)


def make_o2(V, F, m, nz=-0.5, z_floor=0.0, zone=ARCH_ZONE):
    """O1 plus vertical walls from the rim edges of the inner arch zone down to z_floor."""
    V1, F1 = make_o1(V, F, nz)
    ax = np.array(m['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    pt = np.array(m['landmarks']['pternion'])
    s0, L, ms = float(pt[:2] @ ax), m['FL'], m['medial_sign']
    rim = rim_edges(F1, len(V1))
    u = ((V1[:, :2] @ ax) - s0) / L
    med = ms * ((V1[:, :2] - pt[:2]) @ perp)
    ok = (u >= zone[0]) & (u <= zone[1]) & (med > 0) & (V1[:, 2] > z_floor + 0.5)
    rim = rim[ok[rim[:, 0]] & ok[rim[:, 1]]]
    if len(rim) == 0:
        return V1, F1, 0
    used = np.unique(rim)
    new = {int(v): len(V1) + i for i, v in enumerate(used)}
    Vn = np.vstack([V1, np.c_[V1[used][:, :2], np.full(len(used), z_floor)]])
    tris = []
    for a, b in rim:
        tris += [[a, b, new[int(b)]], [a, new[int(b)], new[int(a)]]]
    return Vn, np.vstack([F1, np.array(tris, int)]), int(len(rim))


def make_o3(V, F, zc, height=3.0):
    """Keep the part above z = zc + height: triangles are clipped on the plane (new vertices on the cut edges)."""
    z0 = zc + height
    above = V[:, 2] >= z0
    na = above[F].sum(1)
    keep = F[na == 3]
    Vl = [V]
    tris = [keep]
    cache = {}
    nv = len(V)

    def cut(a, b):
        nonlocal nv
        k = (min(a, b), max(a, b))
        if k not in cache:
            t = (z0 - V[a, 2]) / (V[b, 2] - V[a, 2])
            Vl.append((V[a] + t * (V[b] - V[a]))[None])
            cache[k] = nv
            nv += 1
        return cache[k]
    extra = []
    for tri in F[(na == 1) | (na == 2)]:
        up = [int(v) for v in tri if above[v]]
        dn = [int(v) for v in tri if not above[v]]
        if len(up) == 1:
            a = up[0]
            extra.append([a, cut(a, dn[0]), cut(a, dn[1])])
        else:
            a, b = up
            c = dn[0]
            p, q = cut(a, c), cut(b, c)
            extra += [[a, b, q], [a, q, p]]
    if extra:
        tris.append(np.array(extra, int))
    Vn = np.vstack(Vl)
    Fn = np.vstack(tris)
    used = np.unique(Fn)
    remap = -np.ones(len(Vn), int)
    remap[used] = np.arange(len(used))
    return Vn[used], remap[Fn]


# ---------------------------------------------------------------------------------------------------------------------------------------------------- sections

def medial_dir_of(plane, m):
    h, ew, ewz = plane_frame(plane)
    ax = np.array(m['axis']['direction'])
    perp = np.array([-ax[1], ax[0]])
    return 1 if float(h[:2] @ (m['medial_sign'] * perp)) > 0 else -1


def closed_girth(V, F, plane, L, fp):
    q = dict(DEFAULTS, z_footprint=fp)
    return section_metrics(V, F, np.asarray(plane['origin'], float), np.asarray(plane['normal'], float), L, q, [], 'closed')['girth']


def medial_contact(V, F, plane, L, md, fp=4.0):
    """mm by which the contact points (z <= fp) of the closed section reach beyond the middle of the section on the medial side (> 0: the inner arch touches the floor)."""
    o, n = np.asarray(plane['origin'], float), np.asarray(plane['normal'], float)
    h, ew, ewz = plane_frame(plane)
    segs = plane_section(V, F, o, n)
    segs = segs[segs[:, :, 2].min(1) <= DEFAULTS['z_cap_frac'] * L]
    pts = segs.reshape(-1, 3)
    l = (pts - o) @ h
    mid = 0.5 * (l.min() + l.max())
    c = pts[:, 2] <= fp
    return float((md * (l[c] - mid)).max()) if c.any() else float('-inf')


def arch_rim_height(V, F, plane, L, md, fp=4.0):
    """Closed mesh: height (z, mm) of the first hull vertex above the floor edge on the medial side, i.e. where the taut tape leaves the floor-contact band to bridge the arch."""
    segs, l, zs, w, ewz, origin, h = section_points(V, F, plane, L, 0.0)
    cf = zs <= fp
    q = np.vstack([np.c_[l, w], np.c_[l[cf], np.zeros(int(cf.sum()))]])
    zq = np.r_[zs, np.zeros(int(cf.sum()))]
    hull = ConvexHull(q)
    hv = list(hull.vertices)
    mid = 0.5 * (l.min() + l.max())
    best = None
    for i in range(len(hv)):
        a, b = hv[i], hv[(i + 1) % len(hv)]
        for x, y in ((a, b), (b, a)):
            if q[x][1] < 0.3 and q[y][1] >= 1.0 and md * (q[y][0] - mid) > 0 and md * (q[x][0] - mid) > -1e9:
                if best is None or md * q[x][0] > md * best[0]:
                    best = (q[x][0], zq[y])
    return float(best[1]) if best else float('nan')


def evaluate(V, F, planes, L, md, mesh_open, fps=FPS):
    out = {}
    for n in PLANES:
        out[n] = {}
        for fp in fps:
            q = dict(DEFAULTS, z_footprint=fp)
            g24 = section_metrics(V, F, np.asarray(planes[n]['origin'], float), np.asarray(planes[n]['normal'], float), L, q, [], 'v24')['girth']
            r = section_girth_v25(V, F, planes[n], L, tag=n, medial_dir=md[n], mesh_open=mesh_open, z_footprint=fp)
            out[n][str(fp)] = dict(g24=float(g24), g25=float(r['girth']), rule=bool(r['girth_open_arch_rule']), capped=bool(r['arch_walk_capped']), removed=r['arch_removed_mm'])
    return out


def medial_end_profile(V, F, plane, m, md, ax, s0, fp=4.0):
    """The medial open end of the section in the arch zone: height of the end, the walk length of the withdrawn first draft of 6.2a (15 deg, 3 mm) and the mean angle from the in-plane vertical of the flank over
    0-2, 2-4, 4-8 and 8-12 mm of arc length (deg)."""
    o = np.asarray(plane['origin'], float)
    n = np.asarray(plane['normal'], float)
    h, ew, ewz = plane_frame(plane)
    segs = plane_section(V, F, o, n)
    segs = segs[segs[:, :, 2].min(1) <= DEFAULTS['z_cap_frac'] * m['FL']]
    lines = [c for c in chain_segments(segs) if not c['closed']]
    if not lines:
        return None
    allp = np.vstack([c['points'] for c in lines])
    mid = 0.5 * (((allp - o) @ h).min() + ((allp - o) @ h).max())
    best = None
    for c in lines:
        for end in (0, 1):
            P = c['points'] if end == 0 else c['points'][::-1]
            lE = float((P[0] - o) @ h)
            u = (float(P[0][:2] @ ax) - s0) / m['FL']
            if md * (lE - mid) > 0 and P[0][2] <= fp and ARCH_ZONE[0] <= u <= ARCH_ZONE[1]:
                if best is None or len(P) > len(best):
                    best = P
    if best is None:
        return None
    P = best
    ql, qw = (P - o) @ h, np.clip(P[:, 2], 0, None) / ewz
    s = np.r_[0.0, np.cumsum(np.hypot(np.diff(ql), np.diff(qw)))]
    ang = []
    for a, b in ((0, 2), (2, 4), (4, 8), (8, 12)):
        if s[-1] < b:
            ang.append(float('nan'))
            continue
        l0, l1 = np.interp([a, b], s, ql)
        w0, w1 = np.interp([a, b], s, qw)
        ang.append(float(np.degrees(np.arctan2(abs(l1 - l0), w1 - w0))))
    length, sT, T = _walk_curtain(P, h, ew, ewz, o)
    return dict(zE=float(P[0][2]), walk=float(length), angles=ang)


def section_wh(V, F, plane, L):
    segs, l, zs, w, ewz, origin, h = section_points(V, F, plane, L, 0.0)
    up = zs >= DEFAULTS['width_z_min']
    return dict(W=float(np.ptp(l[up])), Hp=float(zs.max() / ewz))


def closed_info(args):
    path, pid = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness='right')
    planes = planes_of(m)
    md = {n: medial_dir_of(planes[n], m) for n in PLANES}
    return dict(pid=pid, arch_rim_z={n: arch_rim_height(V, F, planes[n], m['FL'], md[n]) for n in ARCH_PLANES},
                wh={n: dict(section_wh(V, F, planes[n], m['FL']), G=float(closed_girth(V, F, planes[n], m['FL'], 4.0))) for n in PLANES})


def one(args):
    path, pid, nzs = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness='right')
    planes = planes_of(m)
    ax = np.array(m['axis']['direction'])
    s0 = float(np.array(m['landmarks']['pternion'])[:2] @ ax)
    md = {n: medial_dir_of(planes[n], m) for n in PLANES}
    L = m['FL']
    res_g = {n: float(closed_girth(V, F, planes[n], L, 4.0)) for n in PLANES}
    res = dict(pid=pid, FL=L, closed={n: {str(fp): float(closed_girth(V, F, planes[n], L, fp)) for fp in FPS} for n in PLANES},
               touch={n: medial_contact(V, F, planes[n], L, md[n]) for n in PLANES}, touch1={n: medial_contact(V, F, planes[n], L, md[n], 1.0) for n in PLANES},
               arch_rim_z={n: arch_rim_height(V, F, planes[n], L, md[n]) for n in ARCH_PLANES}, wh={n: dict(section_wh(V, F, planes[n], L), G=res_g[n]) for n in PLANES}, var={})
    zc = max(m['qc']['floor_offset'], 0.0)
    vs = {'O1': (make_o1(V, F, -0.5), -0.5), 'O3': (make_o3(V, F, zc), None)}
    V2, F2, _ = make_o2(V, F, m, -0.5)
    vs['O2'] = ((V2, F2), -0.5)
    for t in nzs:
        vs[f'O1@{t}'] = (make_o1(V, F, t), t)
        V2, F2, _ = make_o2(V, F, m, t)
        vs[f'O2@{t}'] = ((V2, F2), t)
    for name, ((Vv, Fv), t) in vs.items():
        is_open, info = detect_open_bottom(Vv, Fv, L, zc)
        is_open_l = detect_open_bottom(Vv, Fv, L, zc, dict(component_pick='largest'))[0]
        rim = rim_edges(Fv, len(Vv))
        rz = Vv[np.unique(rim), 2] if len(rim) else np.zeros(1)
        d = dict(detect=bool(is_open), detect_largest=bool(is_open_l), n_components=len(boundary_components(Vv, Fv)), info={k: float(v) for k, v in info.items()}, rim_z=[float(x) for x in np.percentile(rz, [10, 50, 90, 100])],
                 planes=evaluate(Vv, Fv, planes, L, md, True), ends={n: medial_end_profile(Vv, Fv, planes[n], m, md[n], ax, s0) for n in ARCH_PLANES})
        res['var'][name] = d
    return res


def mv_one(args):
    sid, path, side = args
    V, F = load_obj(path)
    V = V * 1000.0
    V[:, 2] -= 4.5
    m = measure_foot(V, F, footedness=side)
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness=side)
    planes = planes_of(m)
    ax = np.array(m['axis']['direction'])
    s0 = float(np.array(m['landmarks']['pternion'])[:2] @ ax)
    md = {n: medial_dir_of(planes[n], m) for n in PLANES}
    zc = max(m['qc']['floor_offset'], 0.0)
    is_open, info = detect_open_bottom(V, F, m['FL'], zc)
    rim = rim_edges(F, len(V))
    rz = V[np.unique(rim), 2]
    ev = evaluate(V, F, planes, m['FL'], md, bool(is_open))
    return dict(sid=sid, FL=m['FL'], detect=bool(is_open), info={k: float(v) for k, v in info.items()}, planes=ev, rim_z=[float(x) for x in np.percentile(rz, [10, 50, 90, 100])],
                ends={n: medial_end_profile(V, F, planes[n], m, md[n], ax, s0) for n in ARCH_PLANES}, wh={n: section_wh(V, F, planes[n], m['FL']) for n in PLANES})


# ---------------------------------------------------------------------------------------------------------------------------------------------------- report

def stats(d):
    d = np.asarray(d, float)
    return dict(n=int(len(d)), mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)) if len(d) > 1 else float('nan'), rms=float(np.sqrt(np.mean(d ** 2))),
                med_abs=float(np.median(np.abs(d))), max_abs=float(np.abs(d).max()), n_over_1_5=int((np.abs(d) > 1.5).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--loading', default='fBW')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--nz-extra', type=float, nargs='*', default=list(NZ_EXTRA), help='additional n_z thresholds of the O1/O2 openings (the spec value -0.5 is always run)')
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, 'open_bottom_validation.json')
    if a.report_only:
        d = json.load(open(jp))
        return report(d['uq'], d['mv'], a, [dict(pid=x['pid'], arch_rim_z=x) for x in d['arch_f']], [dict(pid=x['pid'], arch_rim_z=x) for x in d['arch_m']])
    man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == a.loading and r['qc_ok']]
    if a.limit:
        man = man[:a.limit]
    mvj = []
    for sid in sorted(os.listdir(os.path.join(a.data, 'Foot3D/Multiview'))):
        ev = os.path.join(a.data, 'derived/b4_heights/f3d_eval', f'{sid}_gt_render.json')
        if os.path.exists(ev):
            mvj.append((sid, os.path.join(a.data, 'Foot3D/Multiview', sid, 'mesh.obj'), json.load(open(ev))['side']))
    mb = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == 'mBW' and r['qc_ok']]
    if a.limit:
        mb = mb[:a.limit]
    with Pool(a.workers) as pool:
        ci = pool.map(closed_info, [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid']) for r in man], chunksize=1)
        cim = pool.map(closed_info, [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid']) for r in mb], chunksize=1)
        uq = pool.map(one, [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid'], a.nz_extra) for r in man], chunksize=1)
        mv = pool.map(mv_one, mvj, chunksize=1)
    json.dump(dict(uq=uq, mv=mv, loading=a.loading, arch_f=[c['arch_rim_z'] | dict(pid=c['pid']) for c in ci], arch_m=[c['arch_rim_z'] | dict(pid=c['pid']) for c in cim]), open(jp, 'w'))
    report(uq, mv, a, ci, cim)




def report(uq, mv, a, ci, cim):
    fp0 = '4.0'
    Z_ARCH = OPEN_DEFAULTS['arch_cut_mm']
    names = list(uq[0]['var'].keys())
    fill = [v for v in names if v.startswith('O2')]                 # openings with the arch filled down to the floor: the rule should act
    plain = [v for v in names if v.startswith('O1') or v == 'O3']   # open forms without a fill
    main_v = ['O1', 'O2', 'O3'] + [v for v in names if v.endswith('@-0.95')]
    L = [f'# Open-bottom girth rule (spec v2.5, 6.2a, definitive version): validation on UQ {a.loading} ({len(uq)} scans) and the Foot3D Multiview GT meshes ({len(mv)})', '',
         'Rule (`measurement/open_section.py`): without plantar evidence, from every open end of the section polyline on the medial half of IG, D, IG_GB walk up the polyline and delete the points below '
         f'z_arch (IG {Z_ARCH["IG"]}, D {Z_ARCH["D"]}, IG_GB {Z_ARCH["IG_GB"]} mm; walk at most 3 z_arch), then the convex hull of 6.2; `girth_rim` = v2.4 value.  '
         'O1/O2 at n_z < -0.5 are the openings of the specification; `@t` are the same openings with the deletion threshold n_z < t; O3 = horizontal cut at z_c + 3 mm.  '
         'O2 = arch filled down to the floor (the rule should act), O1/O3 = plain open forms.', '']
    # ---- 1 detection
    L += ['## 1. Opening detection (`mesh_open_bottom`, step 1) and rim height', '', '| variant | open (largest component, definitive) | open (lowest component, withdrawn draft) | boundary components (median) | rim z p10 / p50 / p90 / max (median over scans, mm) | footprint ratio (median) |', '|---|---|---|---|---|---|']
    for v in names:
        det = [r['var'][v]['detect_largest'] for r in uq]
        dl_ = [r['var'][v]['detect'] for r in uq]
        nc = [r['var'][v]['n_components'] for r in uq]
        rz = np.median([r['var'][v]['rim_z'] for r in uq], axis=0)
        ra = [r['var'][v]['info'].get('lowest_component_area', np.nan) / r['var'][v]['info'].get('footprint_ref_area', np.nan) for r in uq]
        L.append(f'| {v} | {sum(det)}/{len(det)} | {sum(dl_)}/{len(dl_)} | {np.median(nc):.0f} | {rz[0]:.1f} / {rz[1]:.1f} / {rz[2]:.1f} / {rz[3]:.1f} | {np.nanmedian(ra):.2f} |')
    rzm = np.median([r['rim_z'] for r in mv], axis=0)
    L.append(f'| Multiview GT | {sum(r["detect"] for r in mv)}/{len(mv)} | - | 1 | {rzm[0]:.1f} / {rzm[1]:.1f} / {rzm[2]:.1f} / {rzm[3]:.1f} | '
             f'{np.nanmedian([r["info"].get("lowest_component_area", np.nan) / r["info"].get("footprint_ref_area", np.nan) for r in mv]):.2f} |')
    L.append('')
    L.append('(The note on the columns: the table reads `lowest_component_*` of `info`, which is the component the active picking rule chose.)')
    # ---- 2 z_arch
    L += ['', '## 2. The constants z_arch: height at which the taut tape leaves the floor on the medial side of the closed scans', '',
          'First hull vertex above the floor edge on the medial side of the closed section (contact band 4 mm).  fBW = single foot, full body weight (the source of the constants); mBW = minimal weight '
          '(feet lightly touching).  Paired by person: mBW - fBW.  The two-feet standing stance (half weight per foot) lies between them (inference, not measured).', '',
          '| plane | fBW p10 / median / p90 | constant | mBW median | paired mBW - fBW median (p10 / p90) | n pairs |', '|---|---|---|---|---|---|']
    fm = {c['pid']: c['arch_rim_z'] for c in ci}
    mm = {c['pid']: c['arch_rim_z'] for c in cim}
    archsum = {}
    for n in ARCH_PLANES:
        z = np.array([c['arch_rim_z'][n] for c in ci], float)
        z = z[np.isfinite(z)]
        zm = np.array([c['arch_rim_z'][n] for c in cim], float)
        pr = np.array([mm[k][n] - fm[k][n] for k in mm if k in fm and np.isfinite(mm[k][n]) and np.isfinite(fm[k][n])], float)
        archsum[n] = dict(fbw=[float(x) for x in np.percentile(z, [10, 50, 90])], mbw_median=float(np.nanmedian(zm)), paired=[float(np.median(pr)), float(np.percentile(pr, 10)), float(np.percentile(pr, 90))], n_pairs=int(len(pr)))
        L.append(f'| {n} | {archsum[n]["fbw"][0]:.1f} / {archsum[n]["fbw"][1]:.1f} / {archsum[n]["fbw"][2]:.1f} | {Z_ARCH[n]} | {archsum[n]["mbw_median"]:.1f} | {archsum[n]["paired"][0]:+.1f} ({archsum[n]["paired"][1]:+.1f} / {archsum[n]["paired"][2]:+.1f}) | {len(pr)} |')
    # ---- 3 criterion
    L += ['', f'## 3. Girth against the closed mesh (contact band z_footprint = {fp0} mm), mm, sections split by whether the rule deleted points', '',
          'd25 = open (v2.5) - closed; d24 = open (v2.4) - closed.  Criterion of the decision (spec 15, v2.5 item 5): for sections where the rule is meant to act (arch filled, O2 family) and fired, '
          'median |d25| <= 0.5 and maximum <= 1.5 mm.  Plain open forms and sections where the rule did not fire are not rule failures: their d25 enters sigma_open (section 5).', '',
          '| variant | plane | rule fired (n) | d25 fired: mean / median abs / max abs | pass (fired, O2 only) | not fired (n) | d25 not fired: mean / median abs / max abs | d24 all: mean | RMS d25 all |', '|---|---|---|---|---|---|---|---|---|']
    summ = {}
    for v in names:
        for n in PLANES:
            d25 = np.array([r['var'][v]['planes'][n][fp0]['g25'] - r['closed'][n][fp0] for r in uq])
            d24 = np.array([r['var'][v]['planes'][n][fp0]['g24'] - r['closed'][n][fp0] for r in uq])
            fired = np.array([r['var'][v]['planes'][n][fp0]['rule'] for r in uq])
            ok = np.isfinite(d25)
            fs = stats(d25[ok & fired]) if (ok & fired).any() else None
            ns = stats(d25[ok & ~fired]) if (ok & ~fired).any() else None
            summ[f'{v}/{n}'] = dict(fired=fs, not_fired=ns, d24_mean=float(np.nanmean(d24)), rms=float(np.sqrt(np.nanmean(d25 ** 2))), n_fired=int((ok & fired).sum()), n_not=int((ok & ~fired).sum()))
            if v in main_v:
                cf = f'{fs["mean"]:+.2f} / {fs["med_abs"]:.2f} / {fs["max_abs"]:.2f}' if fs else '-'
                cn = f'{ns["mean"]:+.2f} / {ns["med_abs"]:.2f} / {ns["max_abs"]:.2f}' if ns else '-'
                if v in fill and fs and n in ARCH_PLANES:
                    pas = 'yes' if fs['med_abs'] <= 0.5 and fs['max_abs'] <= 1.5 else 'no'
                else:
                    pas = '-'
                L.append(f'| {v} | {n} | {int((ok & fired).sum())} | {cf} | {pas} | {int((ok & ~fired).sum())} | {cn} | {np.nanmean(d24):+.2f} | {np.sqrt(np.nanmean(d25 ** 2)):.2f} |')
    L += ['', 'All variants, d25 over all sections (mean / median abs / max abs):', '', '| variant | ' + ' | '.join(PLANES) + ' |', '|---|' + '---|' * len(PLANES)]
    for v in names:
        cells = []
        for n in PLANES:
            d = np.array([r['var'][v]['planes'][n][fp0]['g25'] - r['closed'][n][fp0] for r in uq])
            d = d[np.isfinite(d)]
            cells.append(f'{d.mean():+.2f} / {np.median(np.abs(d)):.2f} / {np.abs(d).max():.2f}')
        L.append(f'| {v} | ' + ' | '.join(cells) + ' |')
    # ---- 4 flat feet
    L += ['', '## 4. Flat-foot deletions: the inner arch of the closed mesh touches the floor and the rule fired anyway', '',
          'Touching = the closed section has points within 1 mm (4 mm) of the floor beyond the middle of the section on the medial side.', '',
          '| variant | plane | touching z <= 1 mm (z <= 4 mm) of 100 | fired there (n) | d25 there: mean / median abs / max abs | fired on non-touching (n) | d25 there: mean / max abs |', '|---|---|---|---|---|---|---|']
    flat = {}
    for v in main_v:
        for n in ARCH_PLANES:
            t1 = np.array([r['touch1'][n] > 0 for r in uq])
            t4 = np.array([r['touch'][n] > 0 for r in uq])
            fired = np.array([r['var'][v]['planes'][n][fp0]['rule'] for r in uq])
            d25 = np.array([r['var'][v]['planes'][n][fp0]['g25'] - r['closed'][n][fp0] for r in uq])
            sel, oth = t1 & fired, (~t1) & fired
            flat[f'{v}/{n}'] = dict(touching1=int(t1.sum()), touching4=int(t4.sum()), fired_touching=int(sel.sum()), fired_other=int(oth.sum()),
                                    d25_touching=[float(d25[sel].mean()), float(np.abs(d25[sel]).max())] if sel.any() else None)
            if v in fill or fired.any():
                cs = f'{d25[sel].mean():+.2f} / {np.median(np.abs(d25[sel])):.2f} / {np.abs(d25[sel]).max():.2f}' if sel.any() else '-'
                co = f'{d25[oth].mean():+.2f} / {np.abs(d25[oth]).max():.2f}' if oth.any() else '-'
                L.append(f'| {v} | {n} | {int(t1.sum())} ({int(t4.sum())}) | {int(sel.sum())} | {cs} | {int(oth.sum())} | {co} |')
    # ---- 5 sigma_open
    L += ['', '## 5. sigma_open: RMS of (open v2.5 - closed) over all sections, mm', '', '| variant | BG | IG | D | IG_GB | BG, IG, IG_GB pooled | IG, D, IG_GB pooled |', '|---|---|---|---|---|---|---|']
    sig = {}
    for v in names:
        cells, pool3, poolA = [], [], []
        for n in PLANES:
            d = np.array([r['var'][v]['planes'][n][fp0]['g25'] - r['closed'][n][fp0] for r in uq])
            d = d[np.isfinite(d)]
            cells.append(f'{np.sqrt(np.mean(d ** 2)):.2f}')
            if n != 'D':
                pool3 += list(d)
            if n != 'BG':
                poolA += list(d)
        sig[v] = dict(pooled3=float(np.sqrt(np.mean(np.square(pool3)))), pooled_arch=float(np.sqrt(np.mean(np.square(poolA)))))
        L.append(f'| {v} | ' + ' | '.join(cells) + f' | {sig[v]["pooled3"]:.2f} | {sig[v]["pooled_arch"]:.2f} |')
    # ---- 6 z_footprint
    L += ['', '## 6. Contact band z_footprint 0.5 / 4 / 8 mm: open (v2.5) - closed (same band on both sides), mean / median abs / max abs, mm', '',
          '| variant | plane | 0.5 | 4 | 8 |', '|---|---|---|---|---|']
    for v in main_v:
        for n in ('BG', 'IG', 'IG_GB'):
            cells = []
            for fp in FPS:
                d = np.array([r['var'][v]['planes'][n][str(fp)]['g25'] - r['closed'][n][str(fp)] for r in uq])
                d = d[np.isfinite(d)]
                cells.append(f'{d.mean():+.2f} / {np.median(np.abs(d)):.2f} / {np.abs(d).max():.2f}')
            L.append(f'| {v} | {n} | ' + ' | '.join(cells) + ' |')
    # ---- 7 Multiview
    L += ['', '## 7. Foot3D Multiview GT meshes (bottom-open as scanned): v2.5 - v2.4 (= -(girth_rim - girth)), mm', '',
          '| plane | z_footprint | v2.5 - v2.4 mean | median | min | max | rule fired (cases) | walk capped (cases) |', '|---|---|---|---|---|---|---|---|']
    mvs = {}
    for n in PLANES:
        for fp in FPS:
            d = np.array([r['planes'][n][str(fp)]['g25'] - r['planes'][n][str(fp)]['g24'] for r in mv])
            nf = sum(1 for r in mv if r['planes'][n][str(fp)]['rule'])
            nc = sum(1 for r in mv if r['planes'][n][str(fp)]['capped'])
            mvs[f'{n}/{fp}'] = dict(mean=float(np.nanmean(d)), median=float(np.nanmedian(d)), min=float(np.nanmin(d)), max=float(np.nanmax(d)), fired=nf, capped=nc)
            L.append(f'| {n} | {fp} | {np.nanmean(d):+.2f} | {np.nanmedian(d):+.2f} | {np.nanmin(d):+.2f} | {np.nanmax(d):+.2f} | {nf}/{len(mv)} | {nc}/{len(mv)} |')
    L += ['', 'UQ fit G = a + b W + c H\' (m1, closed fBW scans, contact band 4 mm) applied to the Multiview GT meshes, bias / SD of (fit - GT), mm.  Two columns: the GT girth as it is (v2.4) and after the rule '
          '(v2.5).  z_arch comes from the UQ scans only and was not adjusted to the Multiview meshes; it was found on these 14 cases after the fact.', '',
          '| plane | UQ leave-one-person-out SD | GT, v2.4 | GT, v2.5 (rule) |', '|---|---|---|---|']
    fit = {}
    for n in PLANES:
        Xu = np.array([[1, r['wh'][n]['W'], r['wh'][n]['Hp']] for r in uq])
        yu = np.array([r['wh'][n]['G'] for r in uq])
        c = np.linalg.lstsq(Xu, yu, rcond=None)[0]
        loso = []
        for i in range(len(uq)):
            kk = np.arange(len(uq)) != i
            ci_ = np.linalg.lstsq(Xu[kk], yu[kk], rcond=None)[0]
            loso.append(yu[i] - Xu[i] @ ci_)
        Xm = np.array([[1, r['wh'][n]['W'], r['wh'][n]['Hp']] for r in mv])
        g24 = np.array([r['planes'][n][fp0]['g24'] for r in mv])
        g25 = np.array([r['planes'][n][fp0]['g25'] for r in mv])
        e0, e1 = Xm @ c - g24, Xm @ c - g25
        fit[n] = dict(loso_sd=float(np.std(loso, ddof=1)), v24=[float(e0.mean()), float(e0.std(ddof=1))], v25=[float(e1.mean()), float(e1.std(ddof=1))])
        L.append(f'| {n} | {fit[n]["loso_sd"]:.2f} | {e0.mean():+.2f} / {e0.std(ddof=1):.2f} | {e1.mean():+.2f} / {e1.std(ddof=1):.2f} |')
    L += ['', '| case | open | BG | IG | D | IG_GB (v2.5 - v2.4) |', '|---|---|---|---|---|---|']
    for r in mv:
        L.append(f'| {r["sid"]} | {r["detect"]} | ' + ' | '.join(f'{r["planes"][n][fp0]["g25"] - r["planes"][n][fp0]["g24"]:+.2f}' for n in PLANES) + ' |')
    # ---- 8 draft diagnostics
    L += ['', '## 8. Why the first draft (vertical curtain, 15 deg, 3 mm) never fired on Multiview: the medial end of the section in the arch zone', '',
          'Height of the open end, the walk length of the draft, and the mean angle of the flank from the in-plane vertical over arc length 0-2 / 2-4 / 4-8 / 8-12 mm (median over cases).', '',
          '| source | plane | n | end height mm | draft walk length mm | angle 0-2 | 2-4 | 4-8 | 8-12 deg |', '|---|---|---|---|---|---|---|---|---|']

    def prof(rows, label, n):
        rows = [r for r in rows if r]
        if not rows:
            return f'| {label} | {n} | 0 | - | - | - | - | - | - |'
        a_ = np.array([r['angles'] for r in rows], float)
        return (f'| {label} | {n} | {len(rows)} | {np.median([r["zE"] for r in rows]):.1f} | {np.median([r["walk"] for r in rows]):.1f} | ' + ' | '.join(f'{np.nanmedian(a_[:, k]):.0f}' for k in range(4)) + ' |')
    for n in ARCH_PLANES:
        L.append(prof([r['ends'][n] for r in mv], 'Multiview GT', n))
    for v in [x for x in ('O2', 'O2@-0.95') if x in names]:
        for n in ARCH_PLANES:
            L.append(prof([r['var'][v]['ends'][n] for r in uq], f'UQ {v}', n))
    ncap = {v: sum(1 for r in uq for n in ARCH_PLANES if r['var'][v]['planes'][n][fp0]['capped']) for v in names}
    L += ['', 'Walks stopped by the length limit 3 z_arch (`arch_walk_capped`), UQ sections (of 300 per variant): ' + ', '.join(f'{v} {c}' for v, c in ncap.items()) + '.']
    json.dump(dict(summary=summ, flat=flat, sigma_open=sig, multiview=mvs, fit=fit, arch=archsum, capped=ncap), open(os.path.join(a.out, 'open_bottom_summary.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
