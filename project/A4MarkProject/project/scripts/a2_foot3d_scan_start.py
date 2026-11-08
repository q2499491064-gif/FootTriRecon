"""Diagnostic: what does A2 do on Foot3D photos (about 1 mm per pixel) when it starts from the true outline?  Not part of any acceptance judgement; uses the dataset scan of Foot3D Multiview (public), no P01-P06 value.

For every view of the three-view subsets (SAM leg mask, photo, dataset camera, the scan rendered into the view) `relocate_edge` is run on the whole outline from six starts,
with the position prior of the method (1 mm) and without one (3 mm band, unweighted):
  sam        the SAM mask (the start of the method)
  scan       the scan silhouette rendered into the view (the true outline of the scan)
  scan_in    the scan silhouette eroded by `--offset-mm` (a start from the wrong side of the edge)
  scan_out   the scan silhouette dilated by `--offset-mm`
and every outline - the start and the result - is read against the scan silhouette: the position of the polygon relative to the exact outline of the scan (mm, + = outward of the scan edge), as the class means
of the heel (within 15 mm of the heel end point, normal within 60 deg of the foot axis), the toe and the sides (0.2-0.8 of the length), the same classes as `a2_feet_masks.py`.
Questions it answers: from the scan outline does A2 stay (unbiased but insensitive) or push the edge away (biased)?  Does a start on the wrong side come back (sensitive)?  Where is the photo edge relative to the SAM edge
and to the scan edge at the toe and the heel?

    python scripts/a2_foot3d_scan_start.py --data <FootTriRecon-data> --b4-records <folder of <case>_sam.json of the plain B4 run> --out <dir> [--offset-mm 1.5]

Output: `scan_start_views.json` (per view and start the class means), `scan_start_summary.json` and `scan_start_summary.md` (mean, SD and median over the views).
The absolute position against the scan carries the camera-to-scan convention of the dataset (half a pixel is not excluded: the rendered silhouette and the dataset cameras were checked to cover 98.5-100 % of the scan's own normal map, not to the sub-pixel);
differences between two reads of the same view (result against start, SAM against scan start) do not depend on it.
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
from a2_feet_masks import END_COS, END_R_MM, SIDE_SIN, class_shifts, object_scale  # noqa: E402
from a2_foot3d_masks import working_camera  # noqa: E402
from b4_eval_foot3d import camera_from_entry, render_mesh_mask  # noqa: E402
from direct_measure.edge_relocate import NORMAL_SIGMA_PX, _contour, _normals, _resample, colour_axis, relocate_edge, shifted_start, to_space  # noqa: E402
from direct_measure.exact_edge import ExactEdge  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

CLASSES = ('heel', 'toe', 'side')
PRIORS = {'prior1': 1.0, 'noprior': None}
PROFILE_T_MM = np.arange(-6.0, 8.0 + 1e-9, 0.25)           # positions along the outward normal of the scan outline (mm, + = outside the scan edge)


def position_mm(scan_edge, polygon, mm_px):
    """Position of an outline against the outline of the scan: mm, + = outside the scan outline."""
    return -scan_edge.signed_distance(polygon) * mm_px


def class_means(points, normals, values_mm, uv_ends, mm_px):
    c = class_shifts(points, normals, values_mm, uv_ends[0], uv_ends[1], mm_px)
    return {k: v['mean_mm'] for k, v in c.items()}


def class_masks(points, normals, uh, ut, mm_px):
    """The three classes of `a2_feet_masks.class_shifts` as boolean masks over the samples"""
    ax = ut - uh
    length = float(np.linalg.norm(ax))
    ax = ax / length
    along = normals @ ax
    tau = (points - uh) @ ax
    r = END_R_MM / mm_px
    return dict(heel=(np.linalg.norm(points - uh, axis=1) <= r) & (-along >= END_COS), toe=(np.linalg.norm(points - ut, axis=1) <= r) & (along >= END_COS),
                side=(np.abs(along) <= SIDE_SIN) & (tau >= 0.2 * length) & (tau <= 0.8 * length))


def profile_samples(image, sam, scan, mm_px, t_mm=PROFILE_T_MM):
    """(points, outward normals, profiles) of the scan outline: one object -> background profile of the photo (0 = object colour, 1 = background colour; linear RGB, the axis of the SAM mask as in `relocate_edge`)
    along the outward normal of each outline sample, over t_mm.  None when the colour axis is not defined."""
    img = to_space(image, 'linear')
    axis = colour_axis(img, sam, mm_px)
    if axis is None:
        return None
    fg, _, u, contrast = axis
    c = _contour(scan)
    p, _ = _resample(c, 1.0)
    q, nrm = _normals(p, NORMAL_SIGMA_PX)
    p = q + 0.5 * nrm
    t = t_mm / mm_px
    xs = (p[:, 0:1] + nrm[:, 0:1] * t[None, :]).astype(np.float32)
    ys = (p[:, 1:2] + nrm[:, 1:2] * t[None, :]).astype(np.float32)
    prof = np.stack([cv2.remap(img[..., k], xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(3)], axis=-1)
    return p, nrm, ((prof - fg[None, None, :]) @ u) / contrast


def edge_profile(image, sam, scan, mm_px, uv_ends, t_mm=PROFILE_T_MM):
    """The mean object -> background profile of the photo along the outward normals of the scan outline, per class.
    {class: array over t_mm or None when fewer than 20 samples}.  Where the profile crosses 0.5 is the photo edge as a half-covered pixel reads it, with its own width."""
    r = profile_samples(image, sam, scan, mm_px, t_mm)
    if r is None:
        return None
    p, nrm, s = r
    masks = class_masks(p, nrm, uv_ends[0], uv_ends[1], mm_px)
    return {k: (s[m].mean(axis=0) if m.sum() >= 20 else None) for k, m in masks.items()}


def profile_numbers(t_mm, s):
    """position of the 0.5 crossing (first, from the inside), of the steepest rise, and the 10-90 % width (mm) of a profile"""
    def cross(level):
        i = np.nonzero((s[:-1] < level) & (s[1:] >= level))[0]
        if not len(i):
            return None
        i = i[0]
        return float(t_mm[i] + (level - s[i]) / (s[i + 1] - s[i]) * (t_mm[i + 1] - t_mm[i]))
    g = np.gradient(s, t_mm)
    t10, t50, t90 = cross(0.1), cross(0.5), cross(0.9)
    return dict(t50=t50, t_steepest=float(t_mm[int(np.argmax(g))]), width_10_90=None if t10 is None or t90 is None else t90 - t10)


def diagnose_view(image, sam, scan, cam, ends_xyz, offset_mm=1.5):
    """Per start and prior: the class means of the start outline and of the result against the scan outline, and of the shift A2 applied.  `sam`, `scan` bool masks of the image's size."""
    mm_px = object_scale(cam, sam)
    uv = cam.project(np.asarray(ends_xyz, float))[0]
    edge = ExactEdge(scan)
    starts = {'sam': sam, 'scan': scan, 'scan_in': shifted_start(scan, -offset_mm, mm_px), 'scan_out': shifted_start(scan, offset_mm, mm_px)}
    out = dict(mm_per_px=mm_px)
    prof = edge_profile(image, sam, scan, mm_px, uv)
    if prof is not None:
        out['profile'] = {k: None if v is None else v.tolist() for k, v in prof.items()}
    for name, start in starts.items():
        for pname, prior in PRIORS.items():
            r = relocate_edge(image, start, mm_px, prior_mm=prior)
            if not r['ok']:
                out[f'{name}/{pname}'] = dict(ok=False, reason=r['reason'])
                continue
            p, n, sh = r['points'], r['normals'], r['shift_px'] * mm_px
            out[f'{name}/{pname}'] = dict(ok=True, start=class_means(p, n, position_mm(edge, p, mm_px), uv, mm_px), result=class_means(p, n, position_mm(edge, r['polygon'], mm_px), uv, mm_px),
                                          shift=class_means(p, n, sh, uv, mm_px), clear_share=r['n_ok'] / r['n_samples'])
    return out


def summarise(views):
    """{start/prior: {quantity: {class: {n, mean, sd, median}}}} over the views; None class means (fewer than 20 samples) are left out."""
    keys = sorted({k for v in views.values() for k in v if '/' in k})
    out = {}
    for k in keys:
        out[k] = {}
        for q in ('start', 'result', 'shift'):
            out[k][q] = {}
            for c in CLASSES:
                x = np.array([v[k][q][c] for v in views.values() if k in v and v[k].get('ok') and v[k][q][c] is not None], float)
                out[k][q][c] = dict(n=int(len(x)), mean=float(x.mean()) if len(x) else None, sd=float(x.std(ddof=1)) if len(x) > 1 else None, median=float(np.median(x)) if len(x) else None)
    return out


def convergence_gain(summary):
    """per prior and class: 1 - (result(scan_out) - result(scan_in)) / (start(scan_out) - start(scan_in)) of the view-mean class positions: 1 = a start on the wrong side comes back all the way (the result does not depend on the start),
    0 = the result keeps the start (A2 leaves the edge where the mask has it)"""
    out = {}
    for pname in PRIORS:
        i, o = summary.get(f'scan_in/{pname}'), summary.get(f'scan_out/{pname}')
        if i and o:
            out[pname] = {c: float(1.0 - (o['result'][c]['mean'] - i['result'][c]['mean']) / (o['start'][c]['mean'] - i['start'][c]['mean'])) for c in CLASSES}
    return out


def summarise_profiles(views, t_mm=PROFILE_T_MM):
    """per class: the numbers of the profile of every view (mean, SD, median over the views) and of the mean profile over the views, with the mean profile on a 1 mm grid"""
    out = {}
    for c in CLASSES:
        P = np.array([v['profile'][c] for v in views.values() if v.get('profile') and v['profile'][c] is not None], float)
        if len(P) < 2:
            continue
        per = [profile_numbers(t_mm, x) for x in P]
        stat = {}
        for k in ('t50', 't_steepest', 'width_10_90'):
            x = np.array([d[k] for d in per if d[k] is not None], float)
            stat[k] = dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None, median=float(np.median(x))) if len(x) else None
        keep = (np.abs(t_mm - np.round(t_mm)) < 1e-9)
        d = np.array([profile_numbers(t_mm, np.array(v['profile'][c]))['t50'] - v['sam/prior1']['start'][c] for v in views.values()
                      if v.get('profile') and v['profile'][c] is not None and v['sam/prior1'].get('ok') and v['sam/prior1']['start'][c] is not None and profile_numbers(t_mm, np.array(v['profile'][c]))['t50'] is not None], float)
        stat['photo_minus_sam'] = dict(n=int(len(d)), mean=float(d.mean()), sd=float(d.std(ddof=1)), se=float(d.std(ddof=1) / np.sqrt(len(d))), median=float(np.median(d))) if len(d) > 1 else None
        out[c] = dict(n_views=int(len(P)), per_view=stat, mean_profile=profile_numbers(t_mm, P.mean(axis=0)), profile_1mm={f'{t:+.0f}': float(x) for t, x in zip(t_mm[keep], P.mean(axis=0)[keep])})
    return out


def markdown(summary, n_views, profiles=None):
    f = lambda d: f"{d['mean']:+.2f} ({d['sd']:.2f})" if d['mean'] is not None and d['sd'] is not None else '-'
    L = [f'{n_views} views.  Position of the outline against the scan outline (mm, + = outside), mean (SD across views) of the class means; "A2 shift" = what the method applied.', '',
         '| start | prior | start: toe | heel | side | A2 shift: toe | heel | side | result: toe | heel | side |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for k, v in summary.items():
        s, p = k.split('/')
        L.append(f"| {s} | {p} | {f(v['start']['toe'])} | {f(v['start']['heel'])} | {f(v['start']['side'])} | {f(v['shift']['toe'])} | {f(v['shift']['heel'])} | {f(v['shift']['side'])} | {f(v['result']['toe'])} | {f(v['result']['heel'])} | {f(v['result']['side'])} |")
    gain = convergence_gain(summary)
    if gain:
        L += ['', 'Convergence gain of a start 1.5 mm on the wrong side (1 = comes all the way back, 0 = keeps the start): ' + '; '.join(f"{p}: " + ', '.join(f'{c} {x:.2f}' for c, x in g.items()) for p, g in gain.items())]
    if profiles:
        L += ['', 'Photo edge profile along the outward normal of the scan outline (0 = object colour, 1 = background colour; 0 mm = scan edge, + = outside): position of the 0.5 crossing, of the steepest rise and the 10-90 % width, mm,',
              'mean (SD) over the views of each view\'s own numbers, and of the profile averaged over the views.', '',
              '| class | views | 0.5 crossing | steepest rise | 10-90 % width | photo 0.5 crossing minus SAM edge, mean (SE), n | mean profile: 0.5 crossing | steepest | width |', '|---|---:|---|---|---|---|---:|---:|---:|']
        g = lambda d: f"{d['mean']:+.2f} ({d['sd']:.2f})" if d and d['sd'] is not None else '-'
        h = lambda x: '-' if x is None else f'{x:+.2f}'
        for c, v in profiles.items():
            m = v['mean_profile']
            d = v['per_view']['photo_minus_sam']
            L.append(f"| {c} | {v['n_views']} | {g(v['per_view']['t50'])} | {g(v['per_view']['t_steepest'])} | {g(v['per_view']['width_10_90'])} | {'-' if d is None else '%+.2f (%.2f), %d' % (d['mean'], d['se'], d['n'])} | {h(m['t50'])} | {h(m['t_steepest'])} | {h(m['width_10_90'])} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--inputs', default='derived/c2_foot3d/b4_inputs')
    ap.add_argument('--b4-records', required=True, help='folder of the plain B4 records <case>_sam.json (views used, working frame, end points)')
    ap.add_argument('--offset-mm', type=float, default=1.5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', nargs='*', default=None)
    a = ap.parse_args()
    inputs = Path(a.data) / a.inputs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = json.loads((inputs / 'cameras.json').read_text())['cameras']
    subsets = json.loads((inputs / 'three_view_subsets.json').read_text())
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
        for v in subsets[sid]['requested']:
            if v not in rec['views']:
                continue
            sam = cv2.imdecode(np.frombuffer(zbase.read(names[f'{sid}/{v}.png']), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
            img = cv2.imdecode(np.frombuffer(zimg.read(f'{sid}/{v}.jpeg'), np.uint8), cv2.IMREAD_COLOR)
            scan = render_mesh_mask(V, F, camera_from_entry(cams[sid][v])) > 0
            views[f'{sid}/{v}'] = diagnose_view(img, sam, scan, working_camera(cams[sid][v], rec['delta']), ends, a.offset_mm)
            print(f'{sid}/{v}', flush=True)
    summary, profiles = summarise(views), summarise_profiles(views)
    (out / 'scan_start_views.json').write_text(json.dumps(views, indent=1))
    (out / 'scan_start_summary.json').write_text(json.dumps(dict(n_views=len(views), offset_mm=a.offset_mm, summary=summary, convergence_gain=convergence_gain(summary), profiles=profiles), indent=1))
    (out / 'scan_start_summary.md').write_text(markdown(summary, len(views), profiles))
    print(markdown(summary, len(views), profiles))


if __name__ == '__main__':
    main()
