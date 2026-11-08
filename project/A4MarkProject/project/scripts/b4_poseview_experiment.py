"""What to do with a view whose camera pose is uncertain (`view_pose_uncertain` of the C5 chain): G-tier experiment.

One of the three views of a G-tier sample gets a poor pose (board corner noise of `--bad-corner-px` instead of 0.3 px, the focal length shared with the others)
and the estimate is made in these ways:

  good       all views well posed (reference)
  plain      the poorly posed view at full weight (the B4 default)
  bound1/3   plain, with the hull upper bound widened by a 1 / 3 mm pose error of that view (Params.view_sigma_mm; the point estimate is unchanged)
  weighted1/3  as bound, and the rays of that view in the end-sphere fits weighted with 1 / 3 mm (Params.weight_rays_by_view_sigma)
  drop       two-view estimate without that view

    python scripts/b4_poseview_experiment.py --g <G-tier dir with shard*/<sample>/> --step 7 --limit 12 --out poseview.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_eval_g as g  # noqa: E402
from direct_measure.contours import mask_from_contour  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.measure import Params, measure_direct  # noqa: E402
from direct_measure.uncertainty import perturb_camera  # noqa: E402


def result(r, T):
    return (r['FL'] - T['FL'], r['FW'] - T['FW'], r['FL_upper'] - T['FL'], r['FW_upper'] - T['FW'], r['qc']['flags'])


def vs(bad, s):
    return tuple(s if i == bad else 0.0 for i in range(3))


def main():
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    ap = argparse.ArgumentParser()
    ap.add_argument('--g', required=True)
    ap.add_argument('--step', type=int, default=7)
    ap.add_argument('--limit', type=int, default=12)
    ap.add_argument('--bad-corner-px', type=float, default=3.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dirs = sorted(glob.glob(os.path.join(a.g, 'shard*', '*') + '/'), key=lambda d: os.path.basename(d.rstrip('/')))[::a.step][:a.limit]      # by sample name: scans 0035-0038 (train split) first
    print(len(dirs), 'samples')
    variants = (('plain', lambda b: Params()), ('bound1', lambda b: Params(view_sigma_mm=vs(b, 1.0))), ('bound3', lambda b: Params(view_sigma_mm=vs(b, 3.0))),
                ('weighted1', lambda b: Params(view_sigma_mm=vs(b, 1.0), weight_rays_by_view_sigma=True)),
                ('weighted3', lambda b: Params(view_sigma_mm=vs(b, 3.0), weight_rays_by_view_sigma=True)))
    rows = []
    for k, d in enumerate(dirs):
        cams_true, Z, board, T, meta = g.load_sample(d)
        rng = np.random.default_rng(100 + k)
        fs = 1.0 + 0.005 * rng.normal()
        base = [perturb_camera(c, b, rng, 0.3, fs) for c, b in zip(cams_true, board)]
        bad = k % 3
        cams = list(base)
        cams[bad] = perturb_camera(cams_true[bad], board[bad], rng, a.bad_corner_px, fs)
        out = dict(name=os.path.basename(d.rstrip('/')), bad=bad, centre_err=float(np.linalg.norm(cams[bad].centre - cams_true[bad].centre)))

        def inputs(cs):
            contours = [Z[v + '_uv_obs'][Z[v + '_label'] < 2] for v in g.VIEWS]
            masks = [mask_from_contour(Z[v + '_uv_obs'], (c.size[1], c.size[0])) for v, c in zip(g.VIEWS, cs)]
            return contours, masks
        contours, masks = inputs(cams)
        hull = VisualHull(cams, [Silhouette(m) for m in masks])
        for tag, mk in variants:
            try:
                out[tag] = result(measure_direct(cams, None, contours, T['medial_sign'], mk(bad), hull=hull), T)
            except Exception:
                out[tag] = None
        keep = [i for i in range(3) if i != bad]
        try:
            out['drop'] = result(measure_direct([cams[i] for i in keep], None, [contours[i] for i in keep], T['medial_sign'], Params(),
                                                hull=VisualHull([cams[i] for i in keep], [Silhouette(masks[i]) for i in keep])), T)
        except Exception:
            out['drop'] = None
        cg, mg = inputs(base)
        out['good'] = result(measure_direct(base, None, cg, T['medial_sign'], Params(), hull=VisualHull(base, [Silhouette(m) for m in mg])), T)
        rows.append(out)
        print(k, out['name'], 'bad view', bad, 'centre error %.1f mm' % out['centre_err'], flush=True)
    json.dump(rows, open(a.out, 'w'), default=float)
    print('| variant | n | FL median / p90 / max abs error | FW median / p90 / max abs error | upper bound holds FL / FW |\n|---|---:|---|---|---|')
    for tag in ('good', 'plain', 'bound1', 'bound3', 'weighted1', 'weighted3', 'drop'):
        x = np.array([r[tag][:4] for r in rows if r.get(tag)])
        print('| %s | %d | %.2f / %.2f / %.1f | %.2f / %.2f / %.1f | %.0f %% / %.0f %% |' % (
            tag, len(x), np.median(abs(x[:, 0])), np.quantile(abs(x[:, 0]), .9), abs(x[:, 0]).max(), np.median(abs(x[:, 1])), np.quantile(abs(x[:, 1]), .9), abs(x[:, 1]).max(),
            (x[:, 2] >= 0).mean() * 100, (x[:, 3] >= 0).mean() * 100))


if __name__ == '__main__':
    main()
