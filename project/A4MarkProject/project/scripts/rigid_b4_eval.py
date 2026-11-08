"""Rigid-object photos (`rigid_b4_prepare.py` frames and cameras, `rigid_b4_masks.py` masks) against the caliper sizes of the objects.

Three readings of the same masks, none of them needs the foot model:

  silhouette fit   the known solid (box, pentagon prism, lying cylinder; sizes = mean of the caliper readings) is placed on the sheet (centre x, y and yaw are fitted) so that its projected silhouette
                   follows the mask boundaries of the three views; every view keeps its own boundary offset: delta_v = how far the mask edge lies outside the model edge (mean signed distance of the model
                   outline inside the mask, px; mm at the object distance).  A positive delta is a mask that is too fat.  The pose is fixed by the top view (an isotropic offset moves no centre or angle).
  hull footprint   the visual hull of the three masks cut at heights z of the object: oriented bounding rectangle of the section (what the foot machinery reads at the toe and heel stations), against the caliper
                   length and width; the rectangle of the section minus 2 x (delta of the top view) shows what a calibrated edge offset would leave.
  B4               `measure_direct` of the foot chain on the masks as they are (FL along its fitted axis, FW across it), only to show what the foot model does on straight-edged and round objects.

    python scripts/rigid_b4_eval.py --prep <rigid_b4_prepare output> --masks <masks_*.zip> --out <dir> [--label coarse|sam]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from b4_run_c5 import BOX, SIGMA_PX, camera_from_entry  # noqa: E402
from direct_measure.contours import contour_from_mask, drop_border  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
PAPER_CENTRE = np.array([105.0, 148.5])            # paper frame (origin = page corner) of the A4 centre

# caliper truth (user readings, `参考真值/rigid/manifest.json`); sd = spread of the readings
TRUTH = dict(
    cuboid=dict(length=89.8, width=float(np.mean([39.49, 39.89, 39.88, 39.72])), width_sd=float(np.std([39.49, 39.89, 39.88, 39.72], ddof=1)), height=float(np.mean([69.85, 69.87, 69.89]))),
    cube=dict(a=float(np.mean([60.03, 60.18, 60.08, 60.08, 60.09, 60.01])), a_sd=float(np.std([60.03, 60.18, 60.08, 60.08, 60.09, 60.01], ddof=1)), height=float(np.mean([60.0, 60.01, 60.0]))),
    cylinder=dict(diameter=float(np.mean([66.0, 65.99, 65.97])), axis=float(np.mean([39.43, 39.49, 39.42]))),
    pentagon=dict(edge=float(np.mean([58.77, 58.78])), circumradius=float(np.mean([50.0, 50.14, 50.0])), height=float(np.mean([50.14, 50.0]))),
)


def kind_of(group):
    return group.split('_')[0]


def solid_points(kind, pose):
    """3D points (paper frame, mm) whose convex hull is the solid; pose = (cx, cy, yaw rad)."""
    cx, cy, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    t = TRUTH[kind]
    if kind in ('cuboid', 'cube'):
        dx, dy, dz = (t['width'], t['length'], t['height']) if kind == 'cuboid' else (t['a'], t['a'], t['height'])
        xy = np.array([[-dx / 2, -dy / 2], [dx / 2, -dy / 2], [dx / 2, dy / 2], [-dx / 2, dy / 2]])
        base = xy @ rot.T + [cx, cy]
        return np.vstack([np.c_[base, np.zeros(4)], np.c_[base, np.full(4, dz)]])
    if kind == 'pentagon':
        R = t['edge'] / (2 * np.sin(np.pi / 5))
        ang = np.arange(5) * 2 * np.pi / 5
        xy = np.c_[R * np.cos(ang), R * np.sin(ang)] @ rot.T + [cx, cy]
        return np.vstack([np.c_[xy, np.zeros(5)], np.c_[xy, np.full(5, t['height'])]])
    if kind == 'cylinder':                          # lying: the axis is horizontal along (cos yaw, sin yaw), resting on the sheet
        r, L = t['diameter'] / 2, t['axis']
        th = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        axis = np.array([c, s, 0.0])
        perp = np.array([-s, c, 0.0])
        up = np.array([0.0, 0.0, 1.0])
        pts = []
        for sg in (-1, 1):
            centre = np.array([cx, cy, r]) + sg * L / 2 * axis
            pts.append(centre + r * (np.cos(th)[:, None] * perp + np.sin(th)[:, None] * up))
        return np.vstack(pts)
    raise ValueError(kind)


def model_outline(cam, kind, pose, n=240):
    """`n` points (px) equally spaced in arc length along the outline of the projected solid (convex hull of the projected points) and the mean depth."""
    uv, depth = cam.project(solid_points(kind, pose))
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(float)
    closed = np.vstack([hull, hull[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    q = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.c_[np.interp(q, s, closed[:, 0]), np.interp(q, s, closed[:, 1])], float(depth.mean())


def top_init(cam, mask, kind):
    """Start of the pose from the top mask: centroid on the plane z = height / 2 and the minimum-area rectangle angle."""
    ys, xs = np.nonzero(mask)
    ray = cam.rays(np.array([[xs.mean(), ys.mean()]]))[0]
    z = 20.0
    s = (z - cam.centre[2]) / ray[2]
    p = cam.centre + s * ray
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    rect = cv2.minAreaRect(max(cnt, key=cv2.contourArea))
    return p[0], p[1], np.radians(rect[2])


def fit_group(cams, sils, kind, delta_common=False):
    """Pose (cx, cy, yaw) and per-view offsets; the best of several yaw starts."""
    cx0, cy0, yaw0 = top_init(cams[0], sils[0].mask, kind)
    period = {'cuboid': np.pi, 'cube': np.pi / 2, 'cylinder': np.pi, 'pentagon': 2 * np.pi / 5}[kind]

    def residuals(p):
        res = []
        for cam, sil in zip(cams, sils):
            pts, _ = model_outline(cam, kind, p, n=160)
            sd = sil.signed_distance(pts)
            sd = np.where(np.isfinite(sd), sd, -100.0)
            res.append(sd - (np.median(sd) if not delta_common else 0.0))
        r = np.concatenate(res)
        if delta_common:
            r = r - np.median(r)
        return r

    # coarse scan of the yaw (and of the start position) first, then the three best starts are refined; the finite-difference step must be large enough for the float32 distance maps
    cand = []
    for dy in np.linspace(-1, 1, 5):
        for dx in np.linspace(-1, 1, 5):
            for k in range(24):
                p0 = np.array([cx0 + 4.0 * dx, cy0 + 4.0 * dy, yaw0 + k * period / 24.0])
                cand.append((float(np.sum(np.sqrt(1.0 + residuals(p0) ** 2) - 1.0)), p0))
    cand.sort(key=lambda c: c[0])
    best = None
    for _, p0 in cand[:3]:
        sol = least_squares(residuals, p0, loss='soft_l1', f_scale=1.0, x_scale=[5.0, 5.0, 0.05], diff_step=1e-3)
        if best is None or sol.cost < best.cost:
            best = sol
    p = best.x
    out = offsets_at(cams, sils, kind, p)
    out['cost'] = float(best.cost)
    return out


def offsets_at(cams, sils, kind, p):
    """Per-view offsets of the mask edges against the model outline at the pose p (cx, cy, yaw rad)."""
    out = dict(pose=[float(p[0]), float(p[1]), float(np.degrees(p[2]) % 180.0)], views={})
    for v, cam, sil in zip(VIEWS, cams, sils):
        pts, depth = model_outline(cam, kind, p, n=720)
        sd = sil.signed_distance(pts)
        sd = sd[np.isfinite(sd)]
        mm_px = depth / cam.f
        sd_all = sil.signed_distance(pts)
        tan = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
        nrm = np.c_[tan[:, 1], -tan[:, 0]] / np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        by = {}
        for name, sel in (('lr_edges', np.abs(nrm[:, 0]) > 0.87), ('tb_edges', np.abs(nrm[:, 1]) > 0.87)):     # edges facing left / right, and facing up / down in the image
            s = sd_all[sel & np.isfinite(sd_all)]
            by[name] = dict(n=int(len(s)), delta_mm=float(np.median(s) * mm_px) if len(s) >= 10 else None)
        if kind == 'cylinder':                       # round part of the outline (the rims seen from the side) against its straight tangent lines
            w = 8
            a = pts - np.roll(pts, w, axis=0)
            b = np.roll(pts, -w, axis=0) - pts
            turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
            for name, sel in (('arc', (turn > 0.12) & (turn < 0.9)), ('straight', turn < 0.03)):
                s = sd_all[sel & np.isfinite(sd_all)]
                by[name] = dict(n=int(len(s)), delta_mm=float(np.median(s) * mm_px) if len(s) >= 10 else None)
        # mask area outside the model outline dilated by 3 px: shadows, sheet and other regions the mask took in
        model = np.zeros(sil.mask.shape, np.uint8)
        cv2.fillConvexPoly(model, np.round(pts).astype(np.int32), 1)
        near = cv2.dilate(model, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        extra = int((sil.mask & ~near).sum())
        out['views'][v] = dict(delta_px=float(np.median(sd)), delta_mm=float(np.median(sd) * mm_px), spread_px=float(np.subtract(*np.quantile(sd, [.84, .16])) / 2), mm_per_px=float(mm_px),
                               area_px=int(sil.mask.sum()), model_area_px=int(model.sum()), extra_area_px=extra, extra_area_frac=float(extra / max(int(model.sum()), 1)), by_edge=by)
    return out


class Sil(Silhouette):
    def __init__(self, mask, pad=700):                # the whole frame: the distance map is informative everywhere (the fit starts a few mm off)
        super().__init__(mask, pad=pad)
        self.mask = np.asarray(mask) > 0


def hull_sections(cams, masks, kind, pose, zs=(3.0, 8.0, 15.0)):
    """Oriented rectangle of the visual-hull section at heights zs (along the fitted yaw of the solid): extents along and across."""
    hull = VisualHull(cams, [Silhouette(m, pad=60) for m in masks])
    cx, cy, yaw = pose[0], pose[1], np.radians(pose[2])
    out = {}
    g = np.arange(-70.0, 70.1, 0.5)
    X, Y = np.meshgrid(g, g)
    c, s = np.cos(yaw), np.sin(yaw)
    for z in zs:
        px = cx + c * X - s * Y
        py = cy + s * X + c * Y
        pts = np.c_[px.ravel(), py.ravel(), np.full(px.size, z)]
        ok = hull.inside(pts).reshape(X.shape)
        if not ok.any():
            out[str(z)] = None
            continue
        ex_x = X[ok].max() - X[ok].min() + 0.5
        ex_y = Y[ok].max() - Y[ok].min() + 0.5
        out[str(z)] = dict(along_x=float(ex_x), along_y=float(ex_y), area=float(ok.sum() * 0.25))
    return out


def run_b4(cams, masks, groups_info):
    contours = [drop_border(contour_from_mask(m), m.shape) for m in masks]
    sd = tuple(float(groups_info['views'][v]['camera_height_std_mm']) for v in VIEWS)
    p = Params(box=BOX, sigma_px=SIGMA_PX, view_sigma_mm=sd)
    hull = VisualHull(cams, [Silhouette(m, pad=60) for m in masks])
    r = measure_direct(cams, None, contours, 1, p, hull=hull, bounds=False)
    return dict(FL=float(r['FL']), FW=float(r['FW']), axis=[float(x) for x in r['axis']], heel_rho=float(r['heel_rho']), toe_rho=float(r['toe_rho']), flags=list(r['qc']['flags']))


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', type=Path, required=True)
    ap.add_argument('--masks', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--label', default='masks')
    ap.add_argument('--pose-from', type=Path, default=None, help='rigid_eval json whose fitted poses are used as they are (the offsets of another mask source at the same poses)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cams_json = json.loads((a.prep / 'cameras.json').read_text())['cameras']
    groups = json.loads((a.prep / 'groups.json').read_text())
    z = zipfile.ZipFile(a.masks)
    ref = json.loads(a.pose_from.read_text())['groups'] if a.pose_from else None
    res = {}
    for g in sorted(cams_json):
        cams = [camera_from_entry(cams_json[g][v]) for v in VIEWS]
        masks = [cv2.imdecode(np.frombuffer(z.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for v in VIEWS]
        kind = kind_of(g)
        sils = [Sil(m) for m in masks]
        if a.pose_from:
            pose = ref[g]['fit']['pose']
            rec = dict(kind=kind, fit=offsets_at(cams, sils, kind, (pose[0], pose[1], np.radians(pose[2]))))
            rec['fit']['pose_source'] = str(a.pose_from.name)
        else:
            rec = dict(kind=kind, fit=fit_group(cams, sils, kind))
            rec['fit_common_delta'] = fit_group(cams, sils, kind, delta_common=True)['pose']
        rec['sections'] = hull_sections(cams, [m.astype(np.uint8) * 255 for m in masks], kind, rec['fit']['pose'])
        try:
            rec['B4'] = run_b4(cams, [m.astype(np.uint8) * 255 for m in masks], groups[g])
        except Exception as e:                       # noqa: BLE001
            rec['B4'] = dict(error=repr(e))
        res[g] = rec
        f = rec['fit']
        print(g, 'pose', np.round(f['pose'], 1), 'delta_mm', {v: round(x['delta_mm'], 2) for v, x in f['views'].items()}, flush=True)
    (a.out / f'rigid_eval_{a.label}.json').write_text(json.dumps(dict(truth=TRUTH, groups=res), indent=1))


if __name__ == '__main__':
    main()
