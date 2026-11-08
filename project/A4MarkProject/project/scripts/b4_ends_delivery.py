"""Why does the "ends only" edge offset b_end arrive at the end points of FL only in part (heel about 88 %, toe about 46 % of the nominal shift on C5)?

Point estimates only (no Monte Carlo).  For every group the same B4 measurement is repeated with the offset applied in different ways and the shift of the two end points along the axis of the unshifted
measurement is read off (heel: pternion moves back, toe: acropodion moves forward; share = shift / |b_end|):

  deployed       the "ends only" option as run_b4_direct.run builds it (deployed classes heel / toe, offset field smoothed by ENDS_TAPER_MM = 3 mm, contours moved by the field, silhouettes eroded by it)
  class          the same without the taper (the field is the class indicator itself)
  rays_used      oracle: exactly the contour points whose rays the sphere of that end uses (the inliers of the unshifted fit) move by b_end, no taper
  uniform        the whole outline moves by b_end (the scalar mode with b = b_end): the response of the sphere fit itself
  position       class by position only (u < 0.12, u > 0.88, any height), no taper: shows what the height limits of the classes (heel z <= 50 mm, toe z <= 40 mm) cost

and, for the deployed field, per view and end (a) which deployed class the contour points whose rays the sphere uses (its inliers) have, (b) the applied share (field / b_end) at those points.

    python scripts/b4_ends_delivery.py --data <data> --inputs derived/c5/b4_inputs --edge-bias <edge_bias_applied/1 file with b_end_mm> --out <json> [--groups ...] [--sd-mode legacy|remap] [--md <md>]
"""
import argparse
import json
import os
import sys
import zipfile

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
from b4_run_c5 import BOX, SIGMA_PX, VIEWS, camera_from_entry  # noqa: E402
from direct_measure import edge_bias as eb  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.tangent import build_rays, point_line_distance  # noqa: E402

VARIANTS = ('deployed', 'class', 'rays_used', 'uniform', 'position')
CLASS_NAMES = {0: 'no_chord', **{i: c for c, i in eb.CLASS_ID.items()}, eb.CUT_ID: 'cut'}


def load_group(data, inputs, group):
    b4 = os.path.join(data, inputs)
    cams_json = json.load(open(os.path.join(b4, 'cameras.json')))
    info = json.load(open(os.path.join(b4, 'groups.json')))[group]
    cams = [camera_from_entry(cams_json['cameras'][group][v]) for v in VIEWS]
    with zipfile.ZipFile(os.path.join(b4, 'masks_sam_leg.zip')) as z:
        masks = [cv2.imdecode(np.frombuffer(z.read(f'{group}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for v in VIEWS]
    contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
    sd = tuple(float(info['views'][v]['camera_height_std_mm']) for v in VIEWS)
    ms = 1 if info['footedness'] == 'R' else -1
    return cams, masks, contours, ms, Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd)


def chord_frame(cams, hull, view, res, medial_sign, uv, grid=1.0):
    """u, m, z (foot frame of B4's first measurement) of the midpoint of the hull chord of every contour point; NaN where the ray has no chord (the lattice of `deployed_classifier`)."""
    b4 = dict(axis=res['axis'], pternion=res['pternion'], FL=res['FL'])
    centre = 0.5 * (np.asarray(res['landmarks']['pternion'], float) + np.asarray(res['landmarks']['acropodion'], float))
    q = np.round(np.asarray(uv, float) / grid).astype(np.int64)
    uq, inv = np.unique(q, axis=0, return_inverse=True)
    mid, _ = eb.ray_chords(cams, hull, view, uq * grid, centre)
    out = np.full((len(uq), 3), np.nan)
    ok = np.isfinite(mid[:, 0])
    if ok.any():
        u, m, z = eb.foot_frame(mid[ok], b4['axis'], b4['pternion'], b4['FL'], medial_sign)
        out[ok] = np.c_[u, m, z]
    return out[inv.reshape(-1)]


def end_shifts(res, base):
    ax = np.asarray(base['axis'], float)
    s_p = lambda r: float(np.asarray(r['pternion'], float)[:2] @ ax)
    s_a = lambda r: float(np.asarray(r['acropodion'], float)[:2] @ ax)
    return dict(heel=s_p(base) - s_p(res), toe=s_a(res) - s_a(base), FL=res['FL'] - base['FL'], heel_rho=res['heel_rho'], toe_rho=res['toe_rho'], toe_rays=res['toe_rays'], heel_rays=res['heel_rays'],
                toe_z=float(res['acropodion'][2]), heel_z=float(res['pternion'][2]), flags=[f for f in res['qc']['flags'] if 'radius_at_bound' in f or 'fit_failed' in f])


def sphere_inliers(res, p, cams, contours, end):
    """Boolean per contour point (list per view) of the rays the sphere of `end` ('heel' / 'toe') uses: tangency residual below the inlier limit and passing within 1.6 rho of the centre."""
    ax = np.asarray(res['axis'], float)
    rho = res['heel_rho'] if end == 'heel' else res['toe_rho']
    lm = np.asarray(res['pternion'] if end == 'heel' else res['acropodion'], float)
    sign = -1.0 if end == 'heel' else 1.0
    c = lm - sign * rho * np.array([ax[0], ax[1], 0.0])
    c[2] = lm[2]
    O, D, view = build_rays(cams, contours)
    d = point_line_distance(c, O, D)
    lim = p.heel_inlier_mm if end == 'heel' else p.toe_inlier_mm
    cur = (np.abs(d - rho) < lim) & (d < 1.6 * rho)
    out, a = [], 0
    for uv in contours:
        n = len(uv)
        out.append(cur[a:a + n] if n else np.zeros(0, bool))
        a += n
    return out


def measure_variant(cams, masks, contours, ms, p, sd_mode, offs, fields, flags_fn=None):
    """fields[j]: image-sized offset field (px, > 0 inward) or a scalar per view; the contours move by it, the silhouettes are eroded by it."""
    sils = [Silhouette(m, sd_mode=sd_mode) for m in masks]
    moved = []
    for uv, s, f in zip(contours, sils, fields):
        uv = np.asarray(uv, float)
        val = f if np.ndim(f) == 0 else eb.sample_field(f, uv)
        moved.append(uv - np.atleast_1d(val)[:, None] * s.outward_normals(uv) if len(uv) else uv)
    sils = [s.eroded(f) for s, f in zip(sils, fields)]
    return measure_direct(cams, None, moved, ms, p, hull=VisualHull(cams, sils))


def run_group(data, inputs, group, rec, sd_mode):
    cams, masks, contours, ms, p = load_group(data, inputs, group)
    off = np.asarray(eb.edge_offset_px(cams, rec, 'ends')[0], float)
    ppm = eb.px_per_mm_views(cams)
    b_end = float(rec['b_end_mm'])
    sils0 = [Silhouette(m, sd_mode=sd_mode) for m in masks]
    hull0 = VisualHull(cams, sils0)
    base = measure_direct(cams, None, contours, ms, p, hull=hull0)
    shape = [s.shape for s in sils0]
    frame = [chord_frame(cams, hull0, j, base, ms, np.asarray(uv, float).reshape(-1, 2)) if len(uv) else np.zeros((0, 3)) for j, uv in enumerate(contours)]
    ids = []
    for fr in frame:
        i = np.zeros(len(fr), np.uint8)
        ok = np.isfinite(fr[:, 0])
        if ok.any():
            i[ok] = eb.classify(fr[ok, 0], fr[ok, 1], fr[ok, 2])
        ids.append(i)
    end = [eb.end_flags(i) for i in ids]
    inl = {e: sphere_inliers(base, p, cams, contours, e) for e in ('heel', 'toe')}
    taper = eb.ENDS_TAPER_MM
    out = dict(group=group, b_end_mm=b_end, base=dict(FL=base['FL'], axis=base['axis'], heel_rho=base['heel_rho'], toe_rho=base['toe_rho'], toe_z=float(base['acropodion'][2]), heel_z=float(base['pternion'][2]),
                                                    flags=list(base['qc']['flags'])), variants={})

    def field_from(flags, taper_mm):
        return [eb.end_offset_field(shape[j], np.asarray(contours[j], float), flags[j], off[j], taper_mm * ppm[j]) if len(contours[j]) else np.zeros(shape[j], np.float32) for j in range(3)]
    deployed = field_from(end, taper)
    cases = dict(deployed=deployed, **{'class': field_from(end, 0.0)},
                 rays_used=field_from([inl['heel'][j] | inl['toe'][j] for j in range(3)], 0.0),
                 uniform=[float(o) for o in off],
                 position=field_from([(np.isfinite(frame[j][:, 0]) & ((frame[j][:, 0] < eb.HEEL_U) | (frame[j][:, 0] > eb.TOE_U))) if len(frame[j]) else np.zeros(0, bool) for j in range(3)], 0.0))
    for name in VARIANTS:
        res = measure_variant(cams, masks, contours, ms, p, sd_mode, off, cases[name])
        s = end_shifts(res, base)
        s.update(heel_share=s['heel'] / abs(b_end), toe_share=s['toe'] / abs(b_end))
        out['variants'][name] = s
    # which deployed class the contour points of the sphere rays have, and how much of b_end the deployed field applies there
    views = {}
    for j, v in enumerate(VIEWS):
        views[v] = {}
        for e in ('heel', 'toe'):
            sel = inl[e][j]
            n = int(sel.sum())
            if n == 0:
                views[v][e] = dict(n=0)
                continue
            names = [CLASS_NAMES[int(i)] for i in ids[j][sel]]
            share = {c: float(np.mean([x == c for x in names])) for c in sorted(set(names))}
            frac = eb.sample_field(deployed[j], np.asarray(contours[j], float)[sel]) / off[j]
            views[v][e] = dict(n=n, classes=share, end_class_share=float(np.mean(end[j][sel])), applied_share_mean=float(np.mean(frac)), applied_share_min=float(np.min(frac)),
                               u_mean=float(np.nanmean(frame[j][sel, 0])), z_mean=float(np.nanmean(frame[j][sel, 2])), z_max=float(np.nanmax(frame[j][sel, 2])))
    out['rays'] = views
    return out


def _stat(x):
    x = np.asarray(x, float)
    sd = float(x.std(ddof=1)) if len(x) > 1 else float('nan')
    return dict(mean=float(x.mean()), sd=sd, se=sd / np.sqrt(len(x)) if len(x) > 1 else float('nan'), min=float(x.min()), max=float(x.max()), n=int(len(x)))


def summarize(rows):
    S = {}
    for name in VARIANTS:
        for e in ('heel', 'toe'):
            S[f'{name}/{e}'] = _stat([r['variants'][name][f'{e}_share'] for r in rows])
        S[f'{name}/FL'] = _stat([r['variants'][name]['FL'] / (2 * abs(r['b_end_mm'])) for r in rows])
    R = {}
    for e in ('heel', 'toe'):
        for v in VIEWS:
            vals = [r['rays'][v][e] for r in rows if r['rays'][v][e].get('n', 0) > 0]
            if not vals:
                continue
            w = np.array([x['n'] for x in vals], float)
            comp = {}
            for x in vals:
                for c, sh in x['classes'].items():
                    comp[c] = comp.get(c, 0.0) + sh * x['n']
            R[f'{e}/{v}'] = dict(n_mean=float(w.mean()), end_class_share=float(np.average([x['end_class_share'] for x in vals], weights=w)),
                                 applied_share=float(np.average([x['applied_share_mean'] for x in vals], weights=w)), composition={c: float(t / w.sum()) for c, t in sorted(comp.items())})
        allv = [r['rays'][v][e] for r in rows for v in VIEWS if r['rays'][v][e].get('n', 0) > 0]
        wt = np.array([x['n'] for x in allv], float)
        comp = {}
        for x in allv:
            for c, sh in x['classes'].items():
                comp[c] = comp.get(c, 0.0) + sh * x['n']
        R[f'{e}/all'] = dict(n_mean=float(np.mean([sum(r['rays'][v][e].get('n', 0) for v in VIEWS) for r in rows])), end_class_share=float(np.average([x['end_class_share'] for x in allv], weights=wt)), applied_share=float(np.average([x['applied_share_mean'] for x in allv], weights=wt)),
                             composition={c: float(t / wt.sum()) for c, t in sorted(comp.items())})
    G = dict(toe_z=_stat([r['base']['toe_z'] for r in rows]), heel_z=_stat([r['base']['heel_z'] for r in rows]), toe_rho=_stat([r['base']['toe_rho'] for r in rows]), heel_rho=_stat([r['base']['heel_rho'] for r in rows]))
    return dict(shares=S, rays=R, sphere=G)


def markdown(rows, summ, sd_mode):
    L = [f'sd_mode {sd_mode}; {len(rows)} groups; share = shift of the end point / |b_end| (heel and toe), FL share = FL change / (2 |b_end|); mean (SE) [min..max]', '',
         '| variant | heel share | toe share | FL share |', '|---|---|---|---|']
    for name in VARIANTS:
        c = [summ['shares'][f'{name}/{q}'] for q in ('heel', 'toe', 'FL')]
        L.append(f'| {name} | ' + ' | '.join(f"{x['mean']:.2f} ({x['se']:.2f}) [{x['min']:.2f}..{x['max']:.2f}]" for x in c) + ' |')
    g = summ['sphere']
    L += ['', f"Unshifted fits: toe sphere radius {g['toe_rho']['mean']:.1f} mm, centre height {g['toe_z']['mean']:.1f} mm ({g['toe_z']['min']:.1f}..{g['toe_z']['max']:.1f}); heel sphere radius {g['heel_rho']['mean']:.1f} mm, centre height {g['heel_z']['mean']:.1f} mm ({g['heel_z']['min']:.1f}..{g['heel_z']['max']:.1f}).", '',
          'Contour points whose rays the end sphere uses (inliers of the unshifted fit; deployed classes; mean over groups, weighted by the number of rays):', '',
          '| end | view | rays (mean per group) | classed heel/toe | applied share of b_end | other classes of these rays |', '|---|---|---:|---:|---:|---|']
    for e in ('heel', 'toe'):
        for v in VIEWS + ('all',):
            d = summ['rays'].get(f'{e}/{v}')
            if d:
                other = ', '.join(f'{c} {sh:.2f}' for c, sh in d['composition'].items() if c not in ('heel', 'toe'))
                L.append(f"| {e} | {v} | {d.get('n_mean', float('nan')):.0f} | {d['end_class_share']:.2f} | {d['applied_share']:.2f} | {other} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data')
    ap.add_argument('--inputs', default='derived/c5/b4_inputs')
    ap.add_argument('--edge-bias')
    ap.add_argument('--from-json', default=None, help='summarise the groups of an earlier run of this script again (no measurement)')
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--sd-mode', choices=['legacy', 'remap'], default='remap')
    ap.add_argument('--out', required=True)
    ap.add_argument('--md', default=None)
    a = ap.parse_args()
    rows = []
    if a.from_json:
        old = json.load(open(a.from_json))
        rows, a.sd_mode = old['groups'], old['sd_mode']
        groups = []
    else:
        if not (a.data and a.edge_bias):
            ap.error('--data and --edge-bias are required unless --from-json is given')
        rec = eb.load_edge_bias(a.edge_bias)
        groups = a.groups or sorted(json.load(open(os.path.join(a.data, a.inputs, 'groups.json'))))
    for g in groups:
        try:
            r = run_group(a.data, a.inputs, g, rec, a.sd_mode)
        except Exception as e:                               # a group without a usable first measurement is listed, not hidden
            print(g, 'failed:', repr(e), flush=True)
            continue
        if any(f for v in r['variants'].values() for f in v['flags']) or r['base']['flags']:
            r['has_flags'] = True
        rows.append(r)
        print(g, {n: (round(v['heel_share'], 2), round(v['toe_share'], 2)) for n, v in r['variants'].items()}, flush=True)
    summ = summarize(rows)
    json.dump(dict(sd_mode=a.sd_mode, groups=rows, summary=summ), open(a.out, 'w'), indent=1, default=float)
    md = markdown(rows, summ, a.sd_mode)
    if a.md:
        open(a.md, 'w').write(md)
    print(md)


if __name__ == '__main__':
    main()
