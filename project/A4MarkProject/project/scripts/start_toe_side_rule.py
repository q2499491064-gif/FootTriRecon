"""Physical names for the metric-prior starts of the multistart registration: ``prior_fwd`` / ``prior_rev`` (CPU).

Both chains (C5 ``focus_multistart.py``, C2 ``c2_multistart_focus_o.py``) put the template toe (+x) along ``vt[0]``, the first right singular
vector of the top-view visual-hull footprint (``prior_flip0``) or against it (``prior_flip1``). The sign of an SVD vector is arbitrary, so the
flip index has no physical meaning: on the C5 photos the vector points toward the heel (``prior_flip1`` is the valid start in 12 / 12 groups),
on Foot3D toward the toe (``prior_flip0_s1`` in 14 / 14 cases).

Toe-side rule: project the footprint (voxel xy of the hull) on that axis, split the axis into 10 bins between its 0.5 % and 99.5 % percentiles,
take the width (max - min of the perpendicular coordinate) per bin; the end of the axis holding the widest bin (the ball of the foot) is the toe
side. ``prior_fwd`` = template toe toward that side, ``prior_rev`` = the opposite. The rule is compared here with the valid prior start (TOC
residual < 30 px; the sideways start has 70 - 92 px).

Result: 12 / 12 C5 groups and 10 / 10 Foot3D cases with a reliable hull; the 4 Foot3D cases with a mask below 2 % in one view or a FOCUS mask
beside the foot (0042, 0043, 0044, 0048) are not recovered (hull from two views / wrong mask).

    python scripts/start_toe_side_rule.py --c5-runs outputs/c5/locked --foot3d-root outputs/data/foot3d_multiview \
        --c2-output outputs/c2_foot3d --multistart-runs <data>/derived/c2_foot3d/multistart_runs.jsonl --output outputs/toe_side_rule.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reconstruction.foot_seg.geometry import Pt3dCamera, carve_hull  # noqa: E402

BINS = 10
VALID_RESIDUAL_PX = 30.0


def read_mask(folder):
    m = cv2.imread(str(Path(folder) / 'mask.png'), cv2.IMREAD_UNCHANGED)
    return (m[..., 0] if m.ndim == 3 else m) > 0


def hull_voxels(cams, masks, bounds, step):
    keep = [i for i, m in enumerate(masks) if m.mean() >= 0.02]          # the official loader drops masks below 2 %
    cams, masks = [cams[i] for i in keep], [masks[i] for i in keep]
    need = len(cams)
    voxels = carve_hull(cams, masks, bounds, step=step, min_views=need)
    if len(voxels) < 50 and need > 2:
        voxels = carve_hull(cams, masks, bounds, step=step, min_views=need - 1)
    return voxels


def toe_side(voxels):
    xy = voxels[:, :2]
    centre = xy.mean(0)
    axis = np.linalg.svd(xy - centre, full_matrices=False)[2][0]
    t = (xy - centre) @ axis
    p = (xy - centre) @ np.array([-axis[1], axis[0]])
    lo, hi = np.percentile(t, 0.5), np.percentile(t, 99.5)
    edges = np.linspace(lo, hi, BINS + 1)
    width = np.array([float(p[(t >= a) & (t < b)].max() - p[(t >= a) & (t < b)].min()) if ((t >= a) & (t < b)).sum() > 3 else 0.0
                      for a, b in zip(edges[:-1], edges[1:])])
    k = int(np.argmax(width))
    position = (k + 0.5) / BINS * 2 - 1                                   # -1 .. +1 along +axis
    return dict(axis=axis.tolist(), widest_bin=k, widest_pos=position, length=float(hi - lo),
                plus_over_minus_width=float(width[-3:].mean() / max(width[:3].mean(), 1e-9)), toe_on_plus_axis=bool(position > 0))


def c5_forward_start(run):
    """Old name (``prior_flip0`` / ``prior_flip1``) of the ``prior_fwd`` start of one C5 run (toe-side rule of its hull)."""
    run = Path(run)
    pred = run / 'base/focus_runtime/prediction'
    keys = sorted(p.name for p in pred.iterdir() if p.is_dir())
    cams = []
    for k in keys:
        payload = json.loads((pred / k / 'colmap.json').read_text())
        cams.append(Pt3dCamera.from_colmap(payload, payload))
    voxels = hull_voxels(cams, [read_mask(pred / k) for k in keys], ((-105 / 297, 105 / 297), (-0.5, 0.5), (0.0, 0.40)), 0.012)
    return 'prior_flip0' if toe_side(voxels)['toe_on_plus_axis'] else 'prior_flip1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--c5-runs', type=Path, required=True)
    parser.add_argument('--foot3d-root', type=Path, required=True)
    parser.add_argument('--c2-output', type=Path, required=True)
    parser.add_argument('--multistart-runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = {}
    for run in sorted(p for p in args.c5_runs.iterdir() if p.is_dir() and '_killed' not in p.name and (p / 'final/candidate_mm.obj').exists()):
        pred = run / 'base/focus_runtime/prediction'
        keys = sorted(p.name for p in pred.iterdir() if p.is_dir())
        cams = []
        for k in keys:
            payload = json.loads((pred / k / 'colmap.json').read_text())
            cams.append(Pt3dCamera.from_colmap(payload, payload))
        voxels = hull_voxels(cams, [read_mask(pred / k) for k in keys], ((-105 / 297, 105 / 297), (-0.5, 0.5), (0.0, 0.40)), 0.012)   # A4 long side = 1
        multistart = json.loads((run / 'base/focus_runtime/multistart.json').read_text(encoding='utf-8'))
        result = toe_side(voxels)
        fwd = 'prior_flip0' if result['toe_on_plus_axis'] else 'prior_flip1'
        valid = [n for n, v in multistart['starts'].items() if n.startswith('prior') and v['toc_residual_px'] < VALID_RESIDUAL_PX]
        out['c5/' + run.name] = dict(**result, width_rule_fwd_start=fwd, valid_prior_starts=valid)
        print('c5', run.name, 'fwd =', fwd, 'valid:', valid)
    for line in args.multistart_runs.read_text().splitlines():
        record = json.loads(line)
        case = record['case']
        colmap = json.loads((args.foot3d_root / case / 'colmap.json').read_text())
        images = {Path(im['pth']).stem: im for im in colmap['images']}
        keys = record['requested']
        cams = [Pt3dCamera.from_colmap(colmap['camera'], images[k]) for k in keys]
        masks = [read_mask(args.c2_output / 'preds_rot3' / case / k) for k in keys]
        voxels = hull_voxels(cams, masks, ((-0.3, 0.3), (-0.3, 0.3), (0.0, 0.12)), 0.004)                                          # metres
        result = toe_side(voxels)
        fwd = 'prior_flip0' if result['toe_on_plus_axis'] else 'prior_flip1'
        valid = [n for n, v in record['starts'].items() if n.startswith('prior') and v['toc_residual_px'] < VALID_RESIDUAL_PX]
        out['foot3d/' + case] = dict(**result, width_rule_fwd_start=fwd, valid_prior_starts=valid)
        print('foot3d', case, 'fwd =', fwd, 'valid:', valid)
    agree = sum(1 for v in out.values() if any(n.startswith(v['width_rule_fwd_start']) for n in v['valid_prior_starts']))
    print('the rule picks the valid prior start in', agree, 'of', len(out), 'cases')
    args.output.write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
