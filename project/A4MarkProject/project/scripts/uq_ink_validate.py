"""Validation of the ink-footprint closure rule (spec v2.5, 6.2a branch `footprint_source = ink`; learning thread's plan `墨印足迹方案.md`, decision-thread version) on the closed UQ scans.

A synthetic ink print is taken from each closed scan (the part of the surface within eps of the contact height, projected onto the floor; eps 0.5 / 1.0 / 2.0 mm), grown by 0 / 0.5 / 1 mm (ink spread,
not corrected), and moved by a random rigid motion: ideal (none), registration error 0.5 mm / 0.5 deg, re-step 1 mm / 1 deg and 3 mm / 2 deg without registration, and the re-step draws fitted back by the registration of
the scan's low rim (heel, lateral edge, forefoot) to the footprint (`register_footprint`; plain and gated at 3 mm / 2 deg).  The scans are opened four ways:
  O1  faces with n_z < -0.5 deleted (the specification's opening; the rim is high, median 5.9 mm: not realistic, shown for completeness), O2  O1 plus a vertical wall under the inner arch zone,
  O3  horizontal cut at z_c + 3 mm, O1@-0.95 / O2@-0.95  the same with n_z < -0.95 (rim near the floor, like the Foot3D Multiview meshes),
  O4a / O4b  O1@-0.95 plus a bridging skirt of 5 / 15 mm down to the floor and a 40 mm ground ring (a raw hand-held export); the ring is removed by the preprocessing.
Compared on BG, IG, D, IG_GB (contact band 4 mm): closed v2.4 (reference), open by v2.4, open + z_arch rule (6.2a fallback), open + ink rule (D_adj 10 / 15 / 20 mm), and the hybrid
(ink rule + the z_arch walk where the medial end of the section starts far from the footprint).

    python scripts/uq_ink_validate.py --data <FootTriRecon-data> --out <dir> [--workers 2] [--limit N] [--report-only]
"""
import argparse
import gzip
import json
import os
import sys
from multiprocessing import Pool

CLOSE_MODE = os.environ.get('INK_CLOSE_MODE', 'tangent')      # ink_close_mode of the rule: 'tangent' (default, spec T14b) or 'delete' (ablation); set by --close-mode before the workers start

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.ink_section import (Footprint, girth_ink, open_section_points, register_footprint, remove_ground, rigid_perturbation, rim_points)  # noqa: E402
from measurement.open_section import section_girth_v25  # noqa: E402
from measurement.section_truth import planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_open_bottom_validate import closed_girth, make_o1, make_o2, make_o3, medial_contact, medial_dir_of, rim_edges  # noqa: E402

PLANES = ('BG', 'IG', 'D', 'IG_GB')
ARCH = ('IG', 'D', 'IG_GB')
EPS = (0.5, 1.0, 2.0)                                    # ink print = surface within eps of the floor; 1.0 is the main one (a loaded foot prints more than the 0.5 mm patch)
EPS_FULL = (1.0,)                                        # all footprint motions and the growth sweep only at these eps; the other eps get ideal and restep
DILS = (0.0, 0.5, 1.0)
DADJ = (10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 1e9)       # the plan: 10 / 15 / 20; larger values and 'no deletion' (1e9) added after the closed-mesh check showed that the sole itself is farther than 15 mm from the contact patch
DADJ_DIL = (15.0, 30.0)                                  # growth and the hybrid are swept at these only
# footprint motions: name, translation mm, rotation deg, draws (no fit).  The fits start from the draws of `restep` (icp, icpg) and `restep3` (icp3, icp3g); g = gated: the fit is kept only if it moves the footprint by
# <= GATE_MM and <= GATE_DEG from the start, else the start (S1 coordinates) stays and the flag footprint_icp_large is set
PERTS = (('ideal', 0.0, 0.0, 1), ('reg05', 0.5, 0.5, 2), ('restep', 1.0, 1.0, 2), ('restep3', 3.0, 2.0, 2))
FITS = (('icp', 'restep', False), ('icpg', 'restep', True), ('icp3', 'restep3', False), ('icp3g', 'restep3', True))
GATE_MM, GATE_DEG = 3.0, 2.0
OPENINGS = ('O1', 'O2', 'O3', 'O1@-0.95', 'O2@-0.95', 'O4a', 'O4b')
REAL = ('O3', 'O1@-0.95', 'O2@-0.95', 'O4a', 'O4b')
MAIN = dict(eps=1.0, dil=0.0, dadj=15.0)


def make_o4(V, F, t, delta, ring_w=40.0):
    """O1 at threshold t plus, on the boundary ring that encloses the most ground area, a bridging skirt (rim vertex -> floor point `delta` outside) and a flat ground ring `ring_w` wide (a raw export)."""
    from measurement.open_section import boundary_components
    from scipy.spatial import ConvexHull
    Vo, Fo = make_o1(V, F, t)
    comps = boundary_components(Vo, Fo)
    main = max(comps, key=lambda c: ConvexHull(Vo[c, :2]).volume if len(c) >= 3 else 0.0)
    inc = np.zeros(len(Vo), bool)
    inc[main] = True
    n_tri = {}
    be = []
    e = np.sort(np.r_[Fo[:, [0, 1]], Fo[:, [1, 2]], Fo[:, [2, 0]]], axis=1)
    for tri in Fo:
        for i in range(3):
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            n_tri.setdefault((min(a, b), max(a, b)), []).append((a, b, c))
    nvec = np.zeros((len(Vo), 2))
    for (a, b), lst in n_tri.items():
        if len(lst) != 1 or not (inc[a] and inc[b]):
            continue
        a0, b0, c0 = lst[0]
        d = Vo[b0, :2] - Vo[a0, :2]
        nn = np.array([d[1], -d[0]])
        nn /= max(np.linalg.norm(nn), 1e-12)
        if nn @ (Vo[c0, :2] - Vo[a0, :2]) > 0:
            nn = -nn
        nvec[a] += nn
        nvec[b] += nn
        be.append((a, b))
    cen = Vo[main, :2].mean(0)
    for v in main:
        if np.linalg.norm(nvec[v]) < 1e-9:
            nvec[v] = Vo[v, :2] - cen
        nvec[v] /= max(np.linalg.norm(nvec[v]), 1e-12)
    used = np.unique(np.array(be).ravel())
    k = len(Vo)
    gi = {int(v): k + i for i, v in enumerate(used)}
    oi = {int(v): k + len(used) + i for i, v in enumerate(used)}
    G = np.c_[Vo[used, :2] + delta * nvec[used], np.zeros(len(used))]
    O = np.c_[Vo[used, :2] + (delta + ring_w) * nvec[used], np.zeros(len(used))]
    Vn = np.vstack([Vo, G, O])
    tris = []
    for a, b in be:
        tris += [[a, b, gi[int(b)]], [a, gi[int(b)], gi[int(a)]]]
        for q in ([gi[int(a)], gi[int(b)], oi[int(b)]], [gi[int(a)], oi[int(b)], oi[int(a)]]):
            tr = Vn[q]
            if np.cross(tr[1] - tr[0], tr[2] - tr[0])[2] < 0:
                q = [q[0], q[2], q[1]]
            tris.append(q)
    return Vn, np.vstack([Fo, np.array(tris, int)])


def build_openings(V, F, m):
    zc = max(m['qc']['floor_offset'], 0.0)
    out = {}
    out['O1'] = make_o1(V, F, -0.5)
    out['O2'] = make_o2(V, F, m, -0.5)[:2]
    out['O3'] = make_o3(V, F, zc)
    out['O1@-0.95'] = make_o1(V, F, -0.95)
    out['O2@-0.95'] = make_o2(V, F, m, -0.95)[:2]
    out['O4a'] = make_o4(V, F, -0.95, 5.0)
    out['O4b'] = make_o4(V, F, -0.95, 15.0)
    return out


def one(args):
    path, pid, seed = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness='right')
    planes = planes_of(m)
    L = m['FL']
    ax = np.array(m['axis']['direction'])
    s0 = float(np.array(m['landmarks']['pternion'])[:2] @ ax)
    md = {n: medial_dir_of(planes[n], m) for n in PLANES}
    closed = {n: float(closed_girth(V, F, planes[n], L, 4.0)) for n in PLANES}
    touch = {n: medial_contact(V, F, planes[n], L, md[n], 1.0) for n in PLANES}
    rng = np.random.default_rng(seed)
    fps0 = {eps: Footprint.from_mesh_contact(V, F, eps) for eps in EPS}
    cen = {eps: (np.c_[np.nonzero(fp.mask)[1], np.nonzero(fp.mask)[0]].mean(0) * fp.res + [fp.x0, fp.y0]) for eps, fp in fps0.items()}
    # perturbed footprints: (eps, name, draw) -> footprint; the fits need the opened mesh's rim, so they are done per opening below
    pert = {}
    for eps in EPS:
        for name, mm, deg, nd in PERTS:
            if eps not in EPS_FULL and name not in ('ideal', 'restep'):
                continue
            for j in range(nd):
                if mm == 0.0:
                    pert[(eps, name, j)] = fps0[eps]
                else:
                    R, t = rigid_perturbation(rng, mm, deg, cen[eps])
                    pert[(eps, name, j)] = fps0[eps].with_transform(R, t)
    rows = []
    icp_rows = []
    sanity = []
    # closed mesh with its own footprint: the rule must not change a closed mesh
    for n in PLANES:
        sec = open_section_points(V, F, planes[n], L, 0.0)
        for eps in EPS:
            for dadj in DADJ:
                for scope in ('all', 'arch_medial'):
                    r = girth_ink(sec, fps0[eps], tag=n, medial_dir=md[n], d_adj=dadj, far_scope=scope, close_mode=CLOSE_MODE)
                    sanity.append([n, r['girth'] - closed[n], r['arch_fill_suspected'], r['n_deleted'], dadj, eps, scope])
    for oname, (Vo, Fo) in build_openings(V, F, m).items():
        Fg = remove_ground(Vo, Fo, 0.0, 0.5)
        rim = rim_points(Vo, Fg, zmax=4.0)
        secs = {n: open_section_points(Vo, Fg, planes[n], L, 0.0) for n in PLANES}
        base = {}
        for n in PLANES:
            r = section_girth_v25(Vo, Fg, planes[n], L, tag=n, medial_dir=md[n], mesh_open=True)
            base[n] = (r['girth_rim'] - closed[n], r['girth'] - closed[n], bool(r['girth_open_arch_rule']))
        for n in PLANES:
            rows.append([oname, n, 'v24', 0, 0, 0, 0, base[n][0], 0, 0, 0])
            rows.append([oname, n, 'zarch', 0, 0, 0, 0, base[n][1], int(base[n][2]), 0, 0])
        fps = dict(pert)
        for (eps, name, j), fp0 in pert.items():
            for fname, src, gated in FITS:
                if src != name or eps not in EPS_FULL:
                    continue
                fp, info = register_footprint(fp0, rim, ax, s0, L, m['medial_sign'])
                c = cen[eps]
                large = bool(info['dt'] > GATE_MM or info['dth'] > GATE_DEG)
                if gated and large:
                    fp = fp0
                tot = fp.R @ c + fp.t - c
                fps[(eps, fname, j)] = fp
                icp_rows.append([oname, eps, fname, j, float(np.linalg.norm(fp.R @ c + fp.t - c)), float(abs(np.degrees(np.arctan2(fp.R[1, 0], fp.R[0, 0])))), info['rms'], info['n'], info['n_all'],
                                 info['dt'], info['dth'], int(large), float(np.linalg.norm(fp0.R @ c + fp0.t - c)), float(abs(np.degrees(np.arctan2(fp0.R[1, 0], fp0.R[0, 0])))), info['c']])
        for (eps, name, j), fp in fps.items():
            for dil in DILS:
                if dil and (eps not in EPS_FULL or name not in ('ideal', 'restep')):
                    continue
                for dadj in (DADJ if dil == 0.0 else DADJ_DIL):
                    for n in PLANES:
                        if secs[n] is None:
                            continue
                        for scope, suf in (('all', ''), ('arch_medial', '@am')):
                            if scope == 'arch_medial' and n == 'BG':
                                continue
                            r = girth_ink(secs[n], fp, tag=n, medial_dir=md[n], d_adj=dadj, dilate=dil, far_scope=scope, close_mode=CLOSE_MODE)
                            rows.append([oname, n, name + suf, eps, dil, dadj, j, r['girth'] - closed[n], int(r['arch_fill_suspected']), int(r['fill_walk']), r['n_deleted']])
                            if dadj in DADJ_DIL and dil == 0.0 and n in ARCH and name in ('ideal', 'restep', 'icpg'):
                                rh = girth_ink(secs[n], fp, tag=n, medial_dir=md[n], d_adj=dadj, dilate=dil, fill_walk=True, far_scope=scope, close_mode=CLOSE_MODE)
                                rows.append([oname, n, name + suf + '+walk', eps, dil, dadj, j, rh['girth'] - closed[n], int(rh['arch_fill_suspected']), int(rh['fill_walk']), rh['n_deleted']])
    return dict(pid=pid, touch=touch, rows=rows, icp=icp_rows, sanity=sanity, fl=L)


# ---------------------------------------------------------------------------------------------------------------------------------------------------- report

def st(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), med=float(np.median(np.abs(x))), mx=float(np.abs(x).max()), rms=float(np.sqrt(np.mean(x ** 2))))


def cell(s, full=True):
    if s is None:
        return '-'
    return f"{s['mean']:+.2f} / {s['med']:.2f} / {s['mx']:.2f}" + (f" / {s['rms']:.2f}" if full else '')


def ok(s):
    return s is not None and s['med'] <= 0.5 and s['mx'] <= 1.5


def report(res, out, tag=''):
    R = []
    for r in res:
        for row in r['rows']:
            R.append((r['pid'], r['touch'][row[1]] > 0, *row))
    # columns: pid, flat, opening, plane, variant, eps, dil, dadj, draw, d, fill, walk, ndel
    idx = {}
    for t_ in R:
        idx.setdefault((t_[2], t_[3], t_[4]), []).append(t_)

    def sel(opening=None, plane=None, variant=None, eps=None, dil=None, dadj=None, flat=None, planes=None, openings=None):
        out_ = []
        keys = [(o, n, variant) for o in ([opening] if opening else openings) for n in ([plane] if plane else planes)]
        for k in keys:
            for t_ in idx.get(k, []):
                pid, fl, o, n, v, e, di, da, j, d, fill, walk, nd = t_
                if (eps is not None and e != eps) or (dil is not None and di != dil) or (dadj is not None and da != dadj) or (flat is not None and fl != flat):
                    continue
                out_.append(t_)
        return out_

    def dd(**kw):
        """d values; for BG a `@am` variant is the unsuffixed one without deletion (D_adj inf: far low points are projected as in v2.4), `+walk` does not exist."""
        if kw.get('plane') == 'BG' or (kw.get('planes') and tuple(kw['planes']) == ('BG',)):
            v = kw['variant']
            if v.endswith('+walk'):
                return []
            if v.endswith('@am'):
                kw = dict(kw, variant=v[:-3], dadj=1e9)
        return [t_[9] for t_ in sel(**kw)]

    def fills(opening, plane, variant, **kw):
        t = sel(opening=opening, plane=plane, variant=variant, **kw)
        return sum(x[10] for x in t), len(t)

    M = dict(eps=MAIN['eps'], dil=MAIN['dil'], dadj=MAIN['dadj'])
    dtxt = lambda da: 'inf' if da > 1e8 else str(int(da))      # noqa: E731
    L = ['# Ink-footprint closure rule (spec v2.5, 6.2a `footprint_source = ink`): validation on UQ fBW closed scans (synthetic ink print, opened meshes)', '',
         f'{len(res)} scans.  d = girth of the opened mesh - girth of the closed mesh (v2.4, contact band 4 mm), mm.  Cells: mean / median |d| / max |d| / RMS.  Criterion: median |d| <= 0.5 and max |d| <= 1.5 (marked **pass**).',
         f"Configuration of the per-opening tables: ink eps {MAIN['eps']} mm, growth {MAIN['dil']} mm, D_adj {dtxt(MAIN['dadj'])} mm.  Footprint variants: ideal (no motion), reg05 (0.5 mm / 0.5 deg, not fitted), "
         'restep (1 mm / 1 deg, not fitted), restep3 (3 mm / 2 deg, not fitted), icp (restep draws fitted back by the registration of the scan rim to the footprint), icpg (same, gated: the fit is kept only if it moves the footprint by '
         f'<= {GATE_MM:g} mm and <= {GATE_DEG:g} deg, else the S1 start stays and `footprint_icp_large` is set), icp3 / icp3g (restep3 draws).  Suffix `@am`: low points farther than D_adj from the footprint are deleted only on the '
         'medial half of IG, D, IG_GB (everywhere else every low point is projected as in v2.4, BG included); without the suffix they are deleted on every plane (the plan).  `+walk` = hybrid: where the medial end of an arch section starts '
         'far from the footprint the polyline is also walked up to z_arch.', '']
    sa = [(x[0], x[1], x[2], x[3], x[4], x[5], x[6]) for r in res for x in r['sanity']]
    L += ['## 0. Closed meshes with their own footprint: ink - closed v2.4, mean / RMS (the rule is meant for open meshes; a closed mesh keeps v2.4)', '',
          '| plane | scope | eps | ' + ' | '.join(f'D_adj {dtxt(da)}' for da in DADJ) + ' |', '|---|---|---|' + '---|' * len(DADJ)]
    for n in PLANES:
        for scope in ('arch_medial', 'all'):
            if n == 'BG' and scope == 'arch_medial':
                continue
            for eps in EPS:
                c = []
                for da in DADJ:
                    v = st([x[1] for x in sa if x[0] == n and x[4] == da and x[5] == eps and x[6] == scope])
                    c.append(f"{v['mean']:+.2f} / {v['rms']:.2f}")
                L.append(f"| {n} | {scope} | {eps} | " + ' | '.join(c) + ' |')
    L += ['', '## 1. Open - closed per opening and plane', '']
    cols = [('v24', 'open v2.4', {}), ('zarch', 'z_arch rule (fallback)', {}), ('ideal', 'ink, ideal, all planes', M), ('ideal@am', 'ink@am, ideal', M), ('reg05@am', 'ink@am, reg05', M),
            ('restep@am', 'ink@am, restep (no fit)', M), ('restep3@am', 'ink@am, restep3 (no fit)', M), ('icp@am', 'ink@am, restep + fit', M), ('icpg@am', 'ink@am, restep + gated fit', M),
            ('ideal@am+walk', 'hybrid, ideal', M), ('restep@am+walk', 'hybrid, restep', M)]
    L += ['| opening | plane | ' + ' | '.join(c[1] for c in cols) + ' |', '|---|---|' + '---|' * len(cols)]
    for o in OPENINGS:
        for n in PLANES:
            c = []
            for var, _, kw in cols:
                v_ = dd(opening=o, plane=n, variant=var, **kw)
                sv = st(v_)
                c.append(cell(sv) + (' **pass**' if ok(sv) else ''))
            L.append(f'| {o} | {n} | ' + ' | '.join(c) + ' |')
    L += ['', '## 2. D_adj, ink eps and ink growth (realistic openings O3, O1@-0.95, O2@-0.95, O4a, O4b pooled)', '',
          'BG: scope `all` deletes on BG too; with `@am` BG is v2.4 for every low point (the D_adj-independent row `inf`).  Arch planes IG, D, IG_GB pooled.  Growth: ink spread that is not corrected.', '',
          '| variant | eps | growth | D_adj | BG: mean / med / max / RMS | IG, D, IG_GB: mean / med / max / RMS | pass (IG, D, IG_GB) |', '|---|---|---|---|---|---|---|']
    for var in ('ideal', 'ideal@am', 'restep@am', 'icpg@am'):
        for eps in EPS:
            if eps not in EPS_FULL and var not in ('ideal', 'ideal@am', 'restep@am'):
                continue
            for dil in DILS:
                if dil and (eps not in EPS_FULL or var not in ('ideal', 'ideal@am', 'restep@am')):
                    continue
                for da in (DADJ if dil == 0.0 else DADJ_DIL):
                    b = st(dd(openings=REAL, plane='BG', variant=var, eps=eps, dil=dil, dadj=da))
                    a = st(dd(openings=REAL, planes=ARCH, variant=var, eps=eps, dil=dil, dadj=da))
                    L.append(f"| {var} | {eps} | {dil} | {dtxt(da)} | {cell(b)} | {cell(a)} | {'**pass**' if ok(a) else 'no'} |")
    L += ['', '## 3. Flat feet (inner arch of the closed scan touches the floor, z <= 1 mm) against the others (configuration of the header), mean / median |d| / max |d|', '',
          '| opening | plane | z_arch rule: flat | z_arch rule: others | ink@am ideal: flat | ink@am ideal: others | ink@am restep: flat | ink@am restep: others | n flat |', '|---|---|---|---|---|---|---|---|---|']
    for o in OPENINGS:
        for n in ARCH:
            c = []
            for var, extra in (('zarch', {}), ('ideal@am', M), ('restep@am', M)):
                for fl in (True, False):
                    c.append(cell(st(dd(opening=o, plane=n, variant=var, flat=fl, **extra)), False))
            nfl = len({r['pid'] for r in res if r['touch'][n] > 0})
            L.append(f'| {o} | {n} | ' + ' | '.join(c) + f' | {nfl} |')
    ic = [[r['pid']] + x for r in res for x in r['icp']]
    # icp row: pid, opening, eps, name, draw, final trans, final rot, rms, kept, used, corr trans, corr rot, large, start trans, start rot, c
    L += ['', '## 4. Registration of the scan rim to the footprint (signed-distance fit with a free offset c in [0, 3] mm, trimmed, Huber, trust box 4 mm / 3 deg about the start; zones: heel, lateral edge, forefoot, not the medial arch, not the toes)', '',
          'Error = distance of the footprint centroid / rotation from the truth (the unmoved footprint) after the fit.  `icp*g` keeps the fit only if it moved the footprint by <= 3 mm and <= 2 deg, else the start stays '
          '(error = start error).  Start error is 1 mm / 1 deg (icp, icpg) or 3 mm / 2 deg (icp3, icp3g).', '',
          '| opening | fit | eps | start error mm / deg (mean) | final translation error: median / p90 / max (mm) | final rotation error: median / p90 / max (deg) | rim-footprint rms (mm), median | offset c (mm), median | fit rejected by the gate (`footprint_icp_large`) |',
          '|---|---|---|---|---|---|---|---|---|']
    for o in OPENINGS:
        for name in ('icp', 'icpg', 'icp3', 'icp3g'):
            for eps in EPS_FULL:
                v = [x for x in ic if x[1] == o and x[3] == name and x[2] == eps]
                if not v:
                    continue
                tr, ro, rms, cc = (np.array([x[k] for x in v]) for k in (5, 6, 7, 15))
                s_t, s_r = np.mean([x[13] for x in v]), np.mean([x[14] for x in v])
                big = sum(1 for x in v if x[12])
                L.append(f"| {o} | {name} | {eps} | {s_t:.2f} / {s_r:.2f} | {np.median(tr):.2f} / {np.percentile(tr, 90):.2f} / {tr.max():.2f} | {np.median(ro):.2f} / {np.percentile(ro, 90):.2f} / {ro.max():.2f} | {np.nanmedian(rms):.2f} | "
                         f"{np.nanmedian(cc):.2f} | {big} / {len(v)} |")
    L += ['', '## 5. `arch_fill_suspected` (far low points deleted on the medial half of IG, D, IG_GB), variant ideal@am (configuration of the header)', '', '| opening | IG | D | IG_GB | flat feet (any arch plane) |', '|---|---|---|---|---|']
    for o in OPENINGS:
        c = []
        for n in ARCH:
            a_, t_ = fills(o, n, 'ideal@am', **M)
            c.append(f'{a_} / {t_}')
        a_ = t_ = 0
        for n in ARCH:
            x, y = fills(o, n, 'ideal@am', flat=True, **M)
            a_, t_ = a_ + x, t_ + y
        c.append(f'{a_} / {t_}')
        L.append(f'| {o} | ' + ' | '.join(c) + ' |')
    cl = []
    for n in ARCH:
        t = [x for x in sa if x[0] == n and x[4] == MAIN['dadj'] and x[5] == MAIN['eps'] and x[6] == 'arch_medial']
        cl.append(f'{sum(1 for x in t if x[2])} / {len(t)}')
    L += ['', f"False alarms on the closed meshes themselves (same configuration): IG {cl[0]}, D {cl[1]}, IG_GB {cl[2]} (a closed low arch whose medial surface is farther than D_adj from the footprint also fires the flag).", '']
    L += ['## 6. sigma_ink: RMS of (open + ink - closed) over scans, realistic openings, eps and growth of the header, mm', '',
          '| footprint | D_adj | BG (v2.4 projection) | IG | D | IG_GB | IG, D, IG_GB pooled |', '|---|---|---|---|---|---|---|']
    for var in ('ideal@am', 'reg05@am', 'restep@am', 'restep3@am', 'icp@am', 'icpg@am', 'icp3g@am'):
        for da in DADJ:
            row = [st(dd(openings=REAL, plane=n, variant=var, eps=MAIN['eps'], dil=MAIN['dil'], dadj=da)) for n in PLANES]
            pooled = st(dd(openings=REAL, planes=ARCH, variant=var, eps=MAIN['eps'], dil=MAIN['dil'], dadj=da))
            if pooled is None:
                continue
            L.append(f"| {var} | {dtxt(da)} | " + ' | '.join(f"{sv['rms']:.2f}" if sv else '-' for sv in row) + f" | {pooled['rms']:.2f} |")
    L += ['', '## 7. Ink growth (not corrected), variant restep@am, per plane (pooled realistic openings), mean / RMS', '', '| growth | eps | D_adj | IG | D | IG_GB |', '|---|---|---|---|---|---|']
    for dil in DILS:
        for eps in EPS_FULL:
            for da in DADJ_DIL:
                c = []
                for n in ARCH:
                    sv = st(dd(openings=REAL, plane=n, variant='restep@am', eps=eps, dil=dil, dadj=da))
                    c.append(f"{sv['mean']:+.2f} / {sv['rms']:.2f}" if sv else '-')
                L.append(f'| {dil} | {eps} | {dtxt(da)} | ' + ' | '.join(c) + ' |')
    w = sorted(((abs(t_[9]), t_) for t_ in sel(openings=REAL, planes=ARCH, variant='ideal@am', **M)), key=lambda x: -x[0])[:14]
    L += ['', '## 8. Worst cases of ink@am, ideal footprint, configuration of the header (realistic openings, arch planes)', '', '| scan | opening | plane | d (mm) | flat foot on this plane | far low points deleted |', '|---|---|---|---|---|---|']
    for _, t_ in w:
        L.append(f'| {t_[0]} | {t_[2]} | {t_[3]} | {t_[9]:+.2f} | {"yes" if t_[1] else "no"} | {t_[12]} |')
    open(os.path.join(out, f'ink_report{tag}.md'), 'w').write('\n'.join(L) + '\n')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--report-only', action='store_true')
    ap.add_argument('--main-dadj', type=float, default=15.0, help='D_adj of the main configuration in the report')
    ap.add_argument('--main-eps', type=float, default=1.0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--close-mode', choices=('delete', 'tangent'), default=None, help='ink_close_mode (default: tangent, or the environment variable INK_CLOSE_MODE)')
    a = ap.parse_args()
    if a.close_mode:
        os.environ['INK_CLOSE_MODE'] = a.close_mode
    MAIN['dadj'] = a.main_dadj
    MAIN['eps'] = a.main_eps
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, 'ink_validation.json.gz')
    if a.report_only:
        res = json.load(gzip.open(jp, 'rt'))
    else:
        man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok']]
        if a.limit:
            man = man[:a.limit]
        with Pool(a.workers) as pool:
            res = pool.map(one, [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid'], 1000 + i) for i, r in enumerate(man)], chunksize=1)
        json.dump(res, gzip.open(jp, 'wt'))
    L = report(res, a.out, a.tag)
    print('\n'.join(L[:60]))


if __name__ == '__main__':
    main()
