"""Foot3D Multiview: where does the toe-end gap between the photographs and the scan come from?  Public data only (the dataset scan, the published fits, the dataset cameras); no value of P01-P06.

The question: the photo edge lies about 2.5 mm outside the scan outline at the toe, and the B4 FL is long by the same order.  How much of that is (1) the registration of the cameras to the scan, (2) a different
foot or toe pose in the scan and in the photographs, (3) the processing of the scan mesh?  Neither (2) nor (3) can be measured with these data; what can be measured is how the gap is distributed over the outline
and over the views, and what a registration (a rigid motion plus a scale, common to all views of a case) can and cannot produce.

    python scripts/foot3d_ref_split.py views --data <FootTriRecon-data> --b4-records <folder of <case>_sam.json> --out <dir>
    python scripts/foot3d_ref_split.py fit --views <dir>/ref_split_views.json --out <dir>
    python scripts/foot3d_ref_split.py gt --data <FootTriRecon-data> --c2 <results_c2.json> --views <dir>/ref_split_views.json --b4-coverage <edge_sigma_coverage.json> --out <dir>
    python scripts/foot3d_ref_split.py find --data <FootTriRecon-data> --out <dir>

`views`: for every view of the three-view subsets the position (mm, + = outside the scan outline, the classes heel / toe / side of `a2_feet_masks.class_shifts`) of the photo edge (0.5 crossing of the photo profile along the
outward normals of the scan outline, `a2_foot3d_scan_start.edge_profile`), of the SAM mask and of the silhouettes of the published photo-derived meshes (COLMAP surface, FOCUS-O, FOCUS-SFM, FOUND fit) rendered with the
dataset camera; and the geometry of the view (the 3D direction in which a displacement of the toe or heel region moves the outline, as foot-frame components).
`fit`: per source the classes (toe, heel, side from above) explained by (a) a constant, (b) a displacement vector of the region (3 parameters, the view geometry decides what a view sees), (c) a registration: one
translation for toe and heel, with or without a scale of the whole foot; case-resampling intervals; the case / view variance components of the toe gap; and the bound `registration_bound`: the toe offset that an axial
translation and a scale, fitted to the heel and side classes only, predict, against the observed one.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from a2_foot3d_masks import working_camera  # noqa: E402
from a2_foot3d_scan_start import PROFILE_T_MM, class_means, edge_profile, position_mm, profile_numbers, profile_samples  # noqa: E402
from a2_feet_masks import object_scale  # noqa: E402
from b4_eval_foot3d import camera_from_entry, render_mesh_mask  # noqa: E402
from direct_measure.edge_relocate import NORMAL_SIGMA_PX, _contour, _normals, _resample  # noqa: E402
from direct_measure.exact_edge import ExactEdge  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CLASSES = ('heel', 'toe', 'side')
MESH_SOURCES = {'colmap': None, 'focus_o': 'FOCUS_O', 'focus_sfm': 'FOCUS_SFM', 'found': 'FOUND'}
SOURCES = ('photo', 'sam') + tuple(MESH_SOURCES)


def mask_samples(mask, edge, mm_px):
    """(points, outward normals, position against the scan outline in mm, + = outside) of the outline samples of `mask`; None when the mask has no usable outline"""
    c = _contour(mask)
    if c is None:
        return None
    p, _ = _resample(c, 1.0)
    q, nrm = _normals(p, NORMAL_SIGMA_PX)
    q = q + 0.5 * nrm                                               # the contour runs through the centres of the outermost pixels; the edge of the mask is half a pixel further out (as in `profile_samples`)
    return q, nrm, position_mm(edge, q, mm_px)


def mask_positions(mask, edge, mm_px, uv):
    """class means of the position of the outline of `mask` against the scan outline (mm, + = outside); None per class when it has fewer than 20 samples"""
    r = mask_samples(mask, edge, mm_px)
    if r is None:
        return {k: None for k in CLASSES}
    return class_means(r[0], r[1], r[2], uv, mm_px)


CAP_RADIUS_MM = 20.0                   # the toe cap: outline samples within this distance of the toe end point,
CAP_BINS_DEG = (0.0, 20.0, 40.0, 60.0, 80.0)      # by the angle between the outward normal and the projected foot axis
MIN_CAP_SAMPLES = 8


def cap_masks(points, normals, uv, mm_px):
    """one boolean mask over the outline samples per angle bin of the toe cap"""
    ax = (uv[1] - uv[0]) / np.linalg.norm(uv[1] - uv[0])
    near = np.linalg.norm(points - uv[1], axis=1) <= CAP_RADIUS_MM / mm_px
    ang = np.degrees(np.arccos(np.clip(normals @ ax, -1.0, 1.0)))
    return [near & (ang >= lo) & (ang < hi) for lo, hi in zip(CAP_BINS_DEG[:-1], CAP_BINS_DEG[1:])]


def cap_of_mask(mask, edge, mm_px, uv):
    r = mask_samples(mask, edge, mm_px)
    if r is None:
        return [None] * (len(CAP_BINS_DEG) - 1)
    return [None if m.sum() < MIN_CAP_SAMPLES else float(r[2][m].mean()) for m in cap_masks(r[0], r[1], uv, mm_px)]


def cap_of_photo(image, sam, scan, mm_px, uv):
    r = profile_samples(image, sam, scan, mm_px)
    if r is None:
        return [None] * (len(CAP_BINS_DEG) - 1)
    return [None if m.sum() < MIN_CAP_SAMPLES else profile_numbers(PROFILE_T_MM, r[2][m].mean(axis=0))['t50'] for m in cap_masks(r[0], r[1], uv, mm_px)]


def photo_positions(image, sam, scan, mm_px, uv):
    """position of the 0.5 crossing of the photo profile along the outward normals of the scan outline, per class"""
    prof = edge_profile(image, sam, scan, mm_px, uv)
    if prof is None:
        return {k: None for k in CLASSES}
    return {k: None if prof[k] is None else profile_numbers(PROFILE_T_MM, np.asarray(prof[k]))['t50'] for k in CLASSES}


def outline_direction(cam, X, a3, sign):
    """The 3D direction (unit, world frame) in which a displacement of the surface moves the outline along the image direction of `sign * a3` at the point X, and kappa (pixels moved per mm, times mm per pixel at the
    point: about 1).  The direction is perpendicular to the viewing ray; the image of it is parallel to the projected axis."""
    Xc = cam.R @ X + cam.t
    f = np.array([cam.K[0, 0], cam.K[1, 1]])
    J = np.array([[f[0] / Xc[2], 0.0, -f[0] * Xc[0] / Xc[2] ** 2], [0.0, f[1] / Xc[2], -f[1] * Xc[1] / Xc[2] ** 2]])
    r = Xc / np.linalg.norm(Xc)
    b1 = np.cross(r, [0.0, 1.0, 0.0])
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(r, b1)
    B = np.stack([b1, b2], axis=1)
    d2 = J @ (cam.R @ (sign * np.asarray(a3, float)))
    d2 /= np.linalg.norm(d2)
    n = B @ np.linalg.solve(J @ B, d2)
    n /= np.linalg.norm(n)
    return cam.R.T @ n, float(np.linalg.norm(J @ n) * Xc[2] / f[0])


def view_geometry(cam, heel, toe, axis):
    """foot frame (axis a, lateral l = z x a, up z); per end the outline direction in foot-frame components and kappa; camera elevation and azimuth (0 = looking along the foot axis from the toe end)"""
    a3 = np.array([axis[0], axis[1], 0.0])
    a3 /= np.linalg.norm(a3)
    up = np.array([0.0, 0.0, 1.0])
    lat = np.cross(up, a3)
    frame = np.stack([a3, lat, up])
    out = {}
    for name, X, sign in (('toe', toe, 1.0), ('heel', heel, -1.0)):
        n, kappa = outline_direction(cam, X, a3, sign)
        out[name] = dict(n=(frame @ n).tolist(), kappa=kappa)
    cen = -cam.R.T @ cam.t - 0.5 * (heel + toe)
    out['elevation_deg'] = float(np.degrees(np.arcsin(cen[2] / np.linalg.norm(cen))))
    out['azimuth_deg'] = float(np.degrees(np.arctan2(cen @ lat, cen @ a3)))
    return out


def run_views(a):
    inputs = Path(a.data) / a.inputs
    cams = json.loads((inputs / 'cameras.json').read_text())['cameras']
    subsets = json.loads((inputs / 'three_view_subsets.json').read_text())
    sides = {r['sid']: r['footedness_inferred'] for r in json.loads(Path(a.c2).read_text(encoding='utf-8'))['rows']}
    zbase, zimg = zipfile.ZipFile(inputs / 'masks_sam_leg.zip'), zipfile.ZipFile(inputs / 'frames_three_views.zip')
    names = {n.split('/')[-2] + '/' + n.split('/')[-1]: n for n in zbase.namelist() if n.endswith('.png')}
    views = {}
    for sid in sorted(subsets):
        if a.cases and sid not in a.cases:
            continue
        rec = json.loads((Path(a.b4_records) / f'{sid}_sam.json').read_text())
        lm = rec['direct']['landmarks3d']
        ends = np.array([lm['pternion'], lm['acropodion']], float)
        V, F = load_obj(f'{gt_root(a.data)}/{sid}/mesh.obj')
        V = V * 1000.0
        mg = measure_foot(V, F, sides[sid])
        heel, toe, axis = np.array(mg['landmarks']['pternion'], float), np.array(mg['landmarks']['acropodion'], float), np.array(mg['axis']['direction'], float)
        meshes = {}
        for key, folder in MESH_SOURCES.items():
            path = f'{gt_root(a.data)}/{sid}/colmap_mesh.obj' if folder is None else f'{a.data}/paper_fits/{folder}/{sid}/mesh.obj'
            Vm, Fm = load_obj(path)
            meshes[key] = (Vm * 1000.0, Fm)
        for v in subsets[sid]['requested']:
            if v not in rec['views']:
                continue
            sam = cv2.imdecode(np.frombuffer(zbase.read(names[f'{sid}/{v}.png']), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
            img = cv2.imdecode(np.frombuffer(zimg.read(f'{sid}/{v}.jpeg'), np.uint8), cv2.IMREAD_COLOR)
            cam = camera_from_entry(cams[sid][v])
            wcam = working_camera(cams[sid][v], rec['delta'])
            scan = render_mesh_mask(V, F, cam) > 0
            mm_px = object_scale(wcam, sam)
            uv = wcam.project(ends)[0]
            edge = ExactEdge(scan)
            rows = {'photo': photo_positions(img, sam, scan, mm_px, uv), 'sam': mask_positions(sam, edge, mm_px, uv)}
            caps = {'photo': cap_of_photo(img, sam, scan, mm_px, uv), 'sam': cap_of_mask(sam, edge, mm_px, uv)}
            for key, (Vm, Fm) in meshes.items():
                mk = render_mesh_mask(Vm, Fm, cam) > 0
                rows[key], caps[key] = mask_positions(mk, edge, mm_px, uv), cap_of_mask(mk, edge, mm_px, uv)
            views[f'{sid}/{v}'] = dict(case=sid, mm_per_px=mm_px, positions=rows, cap=caps, geometry=view_geometry(cam, heel, toe, axis), FL_gt=mg['FL'], FW_gt=mg['FW'])
            print(f'{sid}/{v}', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ref_split_views.json').write_text(json.dumps(views, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# fits

MAX_ABS_MM = 15.0                      # a class mean beyond this is a failed outline (the SAM side class of three views is at 100+ mm), not an offset
SIDE_MIN_ELEVATION_DEG = 45.0          # the side class is the true lateral / medial outline only in views from above; from low views it is the dorsal line and the contact line


def observations(views, source):
    """[(case, end, y, n(3), kappa, FL, FW)] over the views with a value for the class; `end` is toe, heel or side (side: only views from above, direction = lateral)"""
    obs = []
    for key, v in sorted(views.items()):
        for end in ('toe', 'heel', 'side'):
            y = v['positions'][source][end]
            if y is None or abs(y) > MAX_ABS_MM or (end == 'side' and v['geometry']['elevation_deg'] < SIDE_MIN_ELEVATION_DEG):
                continue
            g = v['geometry'].get(end, dict(n=[0.0, 1.0, 0.0], kappa=1.0))
            obs.append((v['case'], end, float(y), np.array(g['n'], float), float(g['kappa']), float(v['FL_gt']), float(v['FW_gt'])))
    return obs


def design(obs, model):
    """design matrix of `model` for the observations; the outline direction n of an observation is in foot-frame components (a, l, z).
    const        one offset per class                                       (toe, heel, side)
    disp         one displacement vector per end, seen through the view; side: one offset   (3 + 3 + 1)
    trans        one translation for both ends                              (3)
    trans_scale  translation + isotropic scale of the foot about its centre  (3 + 1)
    A scale s about the centre of the foot displaces the toe region by + s FL / 2 along a, the heel region by - s FL / 2 and the sides by s FW / 2 across; the lateral translation cancels in the side class."""
    rows = []
    for case, end, y, n, kappa, FL, FW in obs:
        g = kappa * n if end != 'side' else np.zeros(3)
        sgn = 1.0 if end == 'toe' else -1.0
        scale = FW / 2.0 if end == 'side' else kappa * n[0] * sgn * FL / 2.0
        one = dict(toe=[1.0, 0.0, 0.0], heel=[0.0, 1.0, 0.0], side=[0.0, 0.0, 1.0])[end]
        if model == 'const':
            r = one
        elif model == 'disp':
            r = (list(g) + [0.0] * 3 + [0.0]) if end == 'toe' else ([0.0] * 3 + list(g) + [0.0]) if end == 'heel' else [0.0] * 6 + [1.0]
        elif model == 'trans':
            r = list(g)
        elif model == 'trans_scale':
            r = list(g) + [scale]
        else:
            raise ValueError(model)
        rows.append(r)
    return np.array(rows, float)


def fit_model(obs, model):
    X = design(obs, model)
    y = np.array([o[2] for o in obs])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return beta, float(np.sqrt(np.mean(res ** 2))), res


def case_bootstrap(obs, model, n_boot=400, seed=0):
    cases = sorted({o[0] for o in obs})
    rng = np.random.default_rng(seed)
    by = {c: [o for o in obs if o[0] == c] for c in cases}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(len(cases), size=len(cases))
        sample = [o for i in pick for o in by[cases[i]]]
        try:
            draws.append(fit_model(sample, model)[0])
        except np.linalg.LinAlgError:
            continue
    d = np.array(draws)
    return np.percentile(d, [2.5, 97.5], axis=0)


def variance_components(obs, end):
    """one-way random effect of the case on the offsets at `end`: (grand mean, SD within case, SD between cases, n obs, n cases)"""
    groups = {}
    for case, e, y, *_ in obs:
        if e == end:
            groups.setdefault(case, []).append(y)
    groups = {c: np.array(v) for c, v in groups.items() if len(v) >= 1}
    n_tot, k = sum(len(v) for v in groups.values()), len(groups)
    allv = np.concatenate(list(groups.values()))
    ssw = sum(((v - v.mean()) ** 2).sum() for v in groups.values())
    dfw = n_tot - k
    msw = ssw / dfw if dfw > 0 else float('nan')
    ssb = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in groups.values())
    msb = ssb / (k - 1) if k > 1 else float('nan')
    n0 = (n_tot - sum(len(v) ** 2 for v in groups.values()) / n_tot) / (k - 1) if k > 1 else float('nan')
    var_b = (msb - msw) / n0
    return dict(mean=float(allv.mean()), sd_within=float(np.sqrt(msw)), sd_between=float(np.sqrt(max(var_b, 0.0))), var_between_negative=bool(var_b < 0), n_obs=int(n_tot), n_cases=int(k))


MODELS = ('const', 'disp', 'trans', 'trans_scale')
PARAMS = dict(const=['toe', 'heel', 'side'], disp=['toe_a', 'toe_l', 'toe_z', 'heel_a', 'heel_l', 'heel_z', 'side'], trans=['a', 'l', 'z'], trans_scale=['a', 'l', 'z', 'scale'])


def registration_bound(obs, n_boot=400, seed=0):
    """What a registration (axial translation T and isotropic scale s of the foot about its centre; the floors fix the height and the lateral translation cancels in the side class) can do at the toe, given the other classes.
    T and s are fitted to the heel and side observations only (each class weighted by 1 / its SD), the toe offset they predict is compared with the observed toe offset: predicted, observed and the rest (the part of
    the toe gap that no such registration produces), mean over the toe observations; case-resampling 95 % intervals."""
    sd = {e: np.std([o[2] for o in obs if o[1] == e], ddof=1) for e in ('toe', 'heel', 'side') if sum(o[1] == e for o in obs) > 2}
    cases = sorted({o[0] for o in obs})
    by = {c: [o for o in obs if o[0] == c] for c in cases}

    def once(sample):
        hs = [o for o in sample if o[1] in ('heel', 'side') and o[1] in sd]
        toe = [o for o in sample if o[1] == 'toe']
        w = np.array([1.0 / sd[o[1]] for o in hs])
        X = design(hs, 'trans_scale')[:, [0, 3]]
        beta, *_ = np.linalg.lstsq(X * w[:, None], np.array([o[2] for o in hs]) * w, rcond=None)
        pred = np.array([o[4] * o[3][0] * (beta[0] + beta[1] * o[5] / 2.0) for o in toe])
        y = np.array([o[2] for o in toe])
        return np.array([beta[0], 100 * beta[1], pred.mean(), y.mean(), (y - pred).mean()])
    if 'heel' not in sd or 'side' not in sd:
        return None
    best = once(obs)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(len(cases), size=len(cases))
        try:
            draws.append(once([o for i in pick for o in by[cases[i]]]))
        except (np.linalg.LinAlgError, ValueError):
            continue
    ci = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    names = ['T_axial_mm', 'scale_percent', 'toe_predicted_mm', 'toe_observed_mm', 'toe_rest_mm']
    return {n: dict(value=float(best[i]), lo=float(ci[0][i]), hi=float(ci[1][i])) for i, n in enumerate(names)}


def cap_fit(views, source, n_boot=400, seed=0):
    """the toe cap by the angle between the outline normal and the projected axis: per bin the mean position (SE over the views) and the fit  y = e + d cos(angle)  to the view x bin values (bin-mean cosine):
    e is the part of the toe gap that every outline direction of the cap shows (an offset along the normal: an eroded or dilated tip), d the part that follows the cosine (a rigid shift of the cap along the axis).
    Case-resampling 95 % intervals."""
    edges = np.radians(CAP_BINS_DEG)
    cosm = (np.sin(edges[1:]) - np.sin(edges[:-1])) / (edges[1:] - edges[:-1])
    obs = [(v['case'], k, y) for v in views.values() for k, y in enumerate(v['cap'][source]) if y is not None and abs(y) <= MAX_ABS_MM]
    if len(obs) < 8:
        return None
    bins = []
    for k in range(len(cosm)):
        y = np.array([o[2] for o in obs if o[1] == k])
        bins.append(dict(angle_deg=[CAP_BINS_DEG[k], CAP_BINS_DEG[k + 1]], mean_cos=float(cosm[k]), n=int(len(y)), mean=float(y.mean()) if len(y) else None, se=float(y.std(ddof=1) / np.sqrt(len(y))) if len(y) > 1 else None))

    def lsq(sample):
        X = np.array([[1.0, cosm[o[1]]] for o in sample])
        return np.linalg.lstsq(X, np.array([o[2] for o in sample]), rcond=None)[0]
    beta = lsq(obs)
    cases = sorted({o[0] for o in obs})
    by = {c: [o for o in obs if o[0] == c] for c in cases}
    rng = np.random.default_rng(seed)
    draws = np.array([lsq([o for i in rng.choice(len(cases), len(cases)) for o in by[cases[i]]]) for _ in range(n_boot)])
    ci = np.percentile(draws, [2.5, 97.5], axis=0)
    return dict(bins=bins, e=dict(value=float(beta[0]), lo=float(ci[0][0]), hi=float(ci[1][0])), d=dict(value=float(beta[1]), lo=float(ci[0][1]), hi=float(ci[1][1])))


ELEVATION_BINS_DEG = ((0.0, 45.0), (45.0, 70.0), (70.0, 91.0))


def toe_by_elevation(views, source):
    """toe class mean by the elevation of the camera above the foot: a vertical registration error would show as a difference between low and high views"""
    out = {}
    for lo, hi in ELEVATION_BINS_DEG:
        y = np.array([v['positions'][source]['toe'] for v in views.values() if v['positions'][source]['toe'] is not None and abs(v['positions'][source]['toe']) <= MAX_ABS_MM and lo <= v['geometry']['elevation_deg'] < hi])
        out[f'{lo:.0f}-{min(hi, 90):.0f}'] = dict(n=int(len(y)), mean=float(y.mean()) if len(y) else None, median=float(np.median(y)) if len(y) else None)
    return out


def run_fit(views, n_boot=400):
    out = {}
    for src in SOURCES:
        obs = observations(views, src)
        if not obs:
            continue
        rec = dict(n_toe=sum(o[1] == 'toe' for o in obs), n_heel=sum(o[1] == 'heel' for o in obs), toe=variance_components(obs, 'toe'),
                   heel=variance_components(obs, 'heel') if sum(o[1] == 'heel' for o in obs) > 3 else None, side=variance_components(obs, 'side') if sum(o[1] == 'side' for o in obs) > 3 else None,
                   n_side=sum(o[1] == 'side' for o in obs), models={}, registration_bound=registration_bound(obs, n_boot), cap=cap_fit(views, src, n_boot), toe_by_elevation=toe_by_elevation(views, src))
        for m in MODELS:
            beta, rms, _ = fit_model(obs, m)
            ci = case_bootstrap(obs, m, n_boot)
            rec['models'][m] = dict(rms=rms, params={p: dict(value=float(b), lo=float(ci[0][i]), hi=float(ci[1][i])) for i, (p, b) in enumerate(zip(PARAMS[m], beta))})
        out[src] = rec
    return out


def markdown(fits, views):
    L = [f'{len(views)} views, {len({v["case"] for v in views.values()})} cases.  Position against the scan outline, mm, + = outside the scan.', '',
         '| source | toe: n views, mean (SD within case, SD between cases) | heel: n, mean | side (views from above): n, mean | RMS const | RMS disp | RMS trans | RMS trans+scale |', '|---|---|---|---|---:|---:|---:|---:|']
    for src, r in fits.items():
        t, h, sd = r['toe'], r['heel'], r['side']
        hv = f"{r['n_heel']}, {h['mean']:+.2f}" if h else f"{r['n_heel']}, -"
        sv = f"{r['n_side']}, {sd['mean']:+.2f}" if sd else f"{r['n_side']}, -"
        L.append(f"| {src} | {t['n_obs']}, {t['mean']:+.2f} ({t['sd_within']:.2f}, {t['sd_between']:.2f}) | {hv} | {sv} | " + ' | '.join(f"{r['models'][m]['rms']:.2f}" for m in MODELS) + ' |')
    for m in ('disp', 'trans', 'trans_scale'):
        L += ['', f'Model `{m}` (case-resampling 95 % interval in brackets):', '', '| source | ' + ' | '.join(PARAMS[m]) + ' |', '|---|' + '---:|' * len(PARAMS[m])]
        for src, r in fits.items():
            P = r['models'][m]['params']
            L.append(f'| {src} | ' + ' | '.join(f"{P[p]['value']:+.2f} ({P[p]['lo']:+.2f}, {P[p]['hi']:+.2f})" if p != 'scale' else f"{100 * P[p]['value']:+.2f} % ({100 * P[p]['lo']:+.2f}, {100 * P[p]['hi']:+.2f})" for p in PARAMS[m]) + ' |')
    L += ['', 'Registration bound: T (axial translation) and s (scale) fitted to the heel and side classes only, the toe offset they predict against the observed one (mm; case-resampling 95 % interval in brackets):', '',
          '| source | T (mm) | s (%) | toe predicted | toe observed | toe rest |', '|---|---:|---:|---:|---:|---:|']
    for src, r in fits.items():
        b = r['registration_bound']
        if b:
            L.append(f'| {src} | ' + ' | '.join(f"{b[k]['value']:+.2f} ({b[k]['lo']:+.2f}, {b[k]['hi']:+.2f})" for k in ('T_axial_mm', 'scale_percent', 'toe_predicted_mm', 'toe_observed_mm', 'toe_rest_mm')) + ' |')
    L += ['', 'Toe cap by the angle between the outline normal and the projected foot axis (mean position in mm, SE over the views, n), and  y = e + d cos(angle):  e = offset along every normal of the cap, d = shift of the cap along the axis (95 % interval in brackets):', '',
          '| source | ' + ' | '.join(f'{lo:.0f}-{hi:.0f} deg' for lo, hi in zip(CAP_BINS_DEG[:-1], CAP_BINS_DEG[1:])) + ' | e | d |', '|---|' + '---|' * (len(CAP_BINS_DEG) + 1)]
    for src, r in fits.items():
        c = r['cap']
        if c:
            L.append(f'| {src} | ' + ' | '.join('-' if b['mean'] is None else f"{b['mean']:+.2f} ({b['se']:.2f}, {b['n']})" if b['se'] is not None else f"{b['mean']:+.2f} (-, {b['n']})" for b in c['bins']) + ' | '
                     + ' | '.join(f"{c[k]['value']:+.2f} ({c[k]['lo']:+.2f}, {c[k]['hi']:+.2f})" for k in ('e', 'd')) + ' |')
    L += ['', 'Toe class mean by the elevation of the camera (degrees above the horizon; mean, n):', '', '| source | ' + ' | '.join(f'{lo:.0f}-{min(hi, 90):.0f}' for lo, hi in ELEVATION_BINS_DEG) + ' |', '|---|' + '---|' * len(ELEVATION_BINS_DEG)]
    for src, r in fits.items():
        L.append(f'| {src} | ' + ' | '.join('-' if b['mean'] is None else f"{b['mean']:+.2f} ({b['n']})" for b in r['toe_by_elevation'].values()) + ' |')
    return '\n'.join(L) + '\n'


def run_fit_cmd(a):
    views = json.loads(Path(a.views).read_text())
    fits = run_fit(views, a.n_boot)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ref_split_fit.json').write_text(json.dumps(fits, indent=1))
    md = markdown(fits, views)
    (out / 'ref_split_fit.md').write_text(md)
    print(md)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# the scan mesh, the B4 FL error, the FIND scans

TOE_WINDOW_MM = 30.0                   # the toe region of the mesh checks: the last 30 mm of the foot along its axis
HEIGHTS_MM = np.arange(0.0, 31.0, 1.0)


def mesh_checks(V, F, side):
    """checks of a scan mesh (mm) at the toe: faces, median edge length, boundary edges (holes) and the axial extension of the toe by height: for each 1 mm layer above the floor the largest position along the axis
    minus that of the toe landmark (NaN for a layer without vertices)"""
    m = measure_foot(V, F, side)
    a = np.array(m['axis']['direction'], float)
    a /= np.linalg.norm(a)
    ac = np.array(m['landmarks']['acropodion'], float)
    ext = (V[:, :2] - ac[:2]) @ a
    near = ext > -2 * TOE_WINDOW_MM
    tri = V[F]
    edge = np.median(np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1)[((tri.mean(1)[:, :2] - ac[:2]) @ a) > -TOE_WINDOW_MM])
    ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(ed, axis=0, return_counts=True)
    mid = V[u[c == 1]].mean(1)
    holes = int((((mid[:, :2] - ac[:2]) @ a > -TOE_WINDOW_MM) & (mid[:, 2] > 5.0) & (mid[:, 2] < 60.0)).sum())
    layers = [float(ext[near & (V[:, 2] >= z) & (V[:, 2] < z + 1.0)].max()) if (near & (V[:, 2] >= z) & (V[:, 2] < z + 1.0)).any() else float('nan') for z in HEIGHTS_MM]
    return dict(FL=m['FL'], faces=int(len(F)), toe_edge_mm=float(edge), boundary_edges_near_toe=holes, lowest_toe_vertex_z=float(V[near, 2].min()), toe_tip_z=float(ac[2]), extension_by_height=layers)


def case_means(views, source, cls):
    d = {}
    for v in views.values():
        y = v['positions'][source][cls]
        if y is not None and abs(y) <= MAX_ABS_MM:
            d.setdefault(v['case'], []).append(y)
    return {k: float(np.mean(x)) for k, x in d.items()}


def run_gt(a):
    views = json.loads(Path(a.views).read_text())
    sides = {r['sid']: r['footedness_inferred'] for r in json.loads(Path(a.c2).read_text(encoding='utf-8'))['rows']}
    out = dict(cases={})
    gap = {src: case_means(views, src, 'toe') for src in ('photo', 'sam')}
    for sid in sorted(sides):
        V, F = load_obj(f'{gt_root(a.data)}/{sid}/mesh.obj')
        rec = mesh_checks(V * 1000.0, F, sides[sid])
        rec.update({f'toe_gap_{src}': gap[src].get(sid) for src in gap})
        out['cases'][sid] = rec
    rows = [r for r in out['cases'].values() if r['toe_gap_photo'] is not None]
    gp = np.array([r['toe_gap_photo'] for r in rows])
    out['corr_toe_gap_photo'] = {k: float(np.corrcoef(gp, [f(r) for r in rows])[0, 1]) for k, f in (('log_faces', lambda r: np.log(r['faces'])), ('toe_edge_mm', lambda r: r['toe_edge_mm']), ('FL', lambda r: r['FL']), ('toe_tip_z', lambda r: r['toe_tip_z']))}
    out['n_cases_with_gap'] = len(rows)
    out['n_cases_gap_positive'] = int((gp > 0).sum())
    layers = np.array([r['extension_by_height'] for r in out['cases'].values()], float)
    out['extension_by_height_median'] = {f'{int(z)}': float(np.nanmedian(layers[:, i])) for i, z in enumerate(HEIGHTS_MM) if np.isfinite(layers[:, i]).sum() >= 10}
    if a.b4_coverage:
        cov = json.loads(Path(a.b4_coverage).read_text())['results']
        out['b4_vs_toe_gap'] = {}
        for variant in ('current', 'b_only'):
            err = {r['sid']: r['FL']['estimate'] - r['truth']['FL'] for r in cov if r['variant'] == variant and not r['FL'].get('bounds_only')}
            for src in ('photo', 'sam'):
                cs = [c for c in err if c in gap[src]]
                e, g = np.array([err[c] for c in cs]), np.array([gap[src][c] for c in cs])
                slope, icpt = np.polyfit(g, e, 1)
                out['b4_vs_toe_gap'][f'{variant}/{src}'] = dict(n=len(cs), corr=float(np.corrcoef(e, g)[0, 1]), slope=float(slope), intercept=float(icpt), mean_fl_error=float(e.mean()), mean_toe_gap=float(g.mean()))
    (Path(a.out) / 'ref_split_gt.json').write_text(json.dumps(out, indent=1))
    L = ['| case | faces | toe edge (mm) | boundary edges near toe | lowest toe vertex z | toe tip z | toe gap photo | toe gap SAM |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for sid, r in out['cases'].items():
        L.append(f"| {sid} | {r['faces']} | {r['toe_edge_mm']:.2f} | {r['boundary_edges_near_toe']} | {r['lowest_toe_vertex_z']:.1f} | {r['toe_tip_z']:.1f} | " + ' | '.join('-' if r[k] is None else f'{r[k]:+.2f}' for k in ('toe_gap_photo', 'toe_gap_sam')) + ' |')
    L += ['', f"Cases with a positive photo toe gap: {out['n_cases_gap_positive']}/{out['n_cases_with_gap']}.  Correlation of the photo toe gap (case mean) with: " + ', '.join(f'{k} {v:+.2f}' for k, v in out['corr_toe_gap_photo'].items()),
          '', 'Axial extension of the toe by height above the floor (median over the cases of the largest position along the axis in the 1 mm layer, minus the toe landmark; mm): ' + ', '.join(f'z={k}: {v:+.1f}' for k, v in out['extension_by_height_median'].items() if int(k) % 2 == 0 and int(k) <= 24)]
    if 'b4_vs_toe_gap' in out:
        L += ['', '| B4 run / outline | n cases | mean FL error | mean toe gap | corr | slope | intercept |', '|---|---:|---:|---:|---:|---:|---:|']
        for k, r in out['b4_vs_toe_gap'].items():
            L.append(f"| {k} | {r['n']} | {r['mean_fl_error']:+.2f} | {r['mean_toe_gap']:+.2f} | {r['corr']:+.2f} | {r['slope']:+.2f} | {r['intercept']:+.2f} |")
    (Path(a.out) / 'ref_split_gt.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def find_one(args):
    root, kind, sid, pose = args
    path = f'{root}/{"Meshes_sliced" if kind == "full" else "Meshes_sliced_simplified"}/{sid}/{pose}/{sid}-{pose}.obj'
    if not Path(path).exists():
        return args, None
    V, F = load_obj(path)
    try:
        m = measure_foot(V * 1000.0 if np.abs(V).max() < 5 else V, F, 'left')
    except Exception as e:                                                  # a strongly articulated pose can fail the footprint detection
        return args, dict(error=str(e)[:80])
    return args, dict(FL=m['FL'], FW=m['FW'], faces=int(len(F)))


def run_find(a):
    from multiprocessing import Pool
    root = Path(a.data) / 'Foot3D/Meshes/V1'
    meta = json.loads((root / 'foot3d_slice.json').read_text())['data']
    poses = {(m['Foot ID'], m['Scan ID']): m['pose'] for m in meta}
    jobs = []
    for sid, pose in sorted(poses):
        jobs.append((str(root), 'simp', sid, pose))
        if pose == 'A':
            jobs.append((str(root), 'full', sid, pose))
    with Pool(a.workers) as pool:
        res = {f'{k}/{s}/{p}': r for (_, k, s, p), r in pool.map(find_one, jobs) if r}
    ok = {k: v for k, v in res.items() if 'FL' in v}
    full = {k.split('/', 1)[1]: v for k, v in ok.items() if k.startswith('full/')}
    simp = {k.split('/', 1)[1]: v for k, v in ok.items() if k.startswith('simp/')}
    both = sorted(set(full) & set(simp))
    d = np.array([simp[k]['FL'] - full[k]['FL'] for k in both])
    out = dict(n_full_simplified_pairs=len(both), faces_full_median=float(np.median([full[k]['faces'] for k in both])), faces_simplified_median=float(np.median([simp[k]['faces'] for k in both])),
               fl_simplified_minus_full=dict(mean=float(d.mean()), sd=float(d.std(ddof=1)), min=float(d.min()), max=float(d.max())))
    by = {}
    for k, v in simp.items():
        sid, pose = k.split('/')
        by.setdefault(sid, {})[pose] = v['FL']
    dev = np.array([fl - pp['A'] for pp in by.values() if 'A' in pp for pose, fl in pp.items() if pose != 'A'])
    keep = np.abs(dev) <= 50.0
    out['pose_change'] = dict(n_pairs=int(len(dev)), n_failed_footprint=int((~keep).sum()), median_abs_dFL=float(np.median(np.abs(dev[keep]))), p75_abs_dFL=float(np.percentile(np.abs(dev[keep]), 75)), mean_dFL=float(dev[keep].mean()),
                              note='FL(pose X) - FL(pose A) of the same foot on the simplified meshes; poses are deliberate articulations (dorsiflexion, inversion, toe flexion / abduction), not a re-placement of the foot')
    out['per_mesh'] = res
    (Path(a.out) / 'ref_split_find.json').write_text(json.dumps(out, indent=1))
    md = (f"Full-resolution pose A against the simplified mesh of the same scan ({out['n_full_simplified_pairs']} scans, median {out['faces_full_median']:.0f} -> {out['faces_simplified_median']:.0f} faces): FL simplified minus full "
          f"{d.mean():+.2f} mm (SD {d.std(ddof=1):.2f}, {d.min():+.2f}..{d.max():+.2f}).\n\nFL change between poses of the same foot (simplified meshes, pose X minus pose A, {out['pose_change']['n_pairs']} pairs, "
          f"{out['pose_change']['n_failed_footprint']} left out for a failed footprint): median |dFL| {out['pose_change']['median_abs_dFL']:.2f} mm, 75 % {out['pose_change']['p75_abs_dFL']:.2f} mm.\n")
    (Path(a.out) / 'ref_split_find.md').write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('views')
    v.add_argument('--data', required=True)
    v.add_argument('--c2', required=True, help='results_c2.json (footedness per case)')
    v.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    v.add_argument('--b4-records', required=True)
    v.add_argument('--cases', nargs='*', default=None)
    v.add_argument('--out', required=True)
    f = sub.add_parser('fit')
    f.add_argument('--views', required=True)
    f.add_argument('--n-boot', type=int, default=400)
    f.add_argument('--out', required=True)
    g = sub.add_parser('gt')
    g.add_argument('--data', required=True)
    g.add_argument('--c2', required=True)
    g.add_argument('--views', required=True)
    g.add_argument('--b4-coverage', default=None, help='edge_sigma_coverage.json (B4 FL / FW of the C2 edge bias folder)')
    g.add_argument('--out', required=True)
    d = sub.add_parser('find')
    d.add_argument('--data', required=True)
    d.add_argument('--workers', type=int, default=4)
    d.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd in ('gt', 'find'):
        Path(a.out).mkdir(parents=True, exist_ok=True)
    {'views': run_views, 'fit': run_fit_cmd, 'gt': run_gt, 'find': run_find}[a.cmd](a)


if __name__ == '__main__':
    main()
