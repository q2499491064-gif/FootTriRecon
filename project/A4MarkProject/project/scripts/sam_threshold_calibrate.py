"""SAM logit threshold offset: calibrate tau on the rigid objects, apply it to the foot sets.  CPU.

SAM's mask is `logit > 0`.  The mask of a different threshold, `logit > tau` (tau < 0: larger), moves the boundary by tau / |gradient of the logit| : little where SAM is sure of the edge (steep logit), more where it is
not.  Rigid objects with caliper truth give the tau at which the edge offset delta (mm per side, negative = thin, exact distance to the model outline, as in `a2_rigid_eval.py`) is zero; the same tau on the feet is then
judged by the shifts of the heel end, the toe end and the sides, the B4 FL / FW (`a2_b4_eval.py`) and, locally, the scan comparison.

Input: `logits_480.zip`, `<group>/<view>.npy` float16 (480 x 640 frame of the chain: the frame SAM saw), the logits of the candidate that became the mask (before `clean` and the paper filter), made by
`predictor.predict(..., return_logits=True)` with the prompts and the candidate rule of the chain; `selected.json` {<group>/<view>: {index, score}} (optional, for the record).

    python scripts/sam_threshold_calibrate.py check   --data <FootTriRecon-data> --set rigid|c5|... --logits <dir>  --out <dir>        # (logit > 0) against the stored base masks
    python scripts/sam_threshold_calibrate.py rigid   --data <FootTriRecon-data> --logits <dir> --out <dir> [--taus -3 3 0.25]       # delta(tau) on the rigid objects, tau*, leave-one-object-out
    python scripts/sam_threshold_calibrate.py apply   --data <FootTriRecon-data> --set c5|p1scan|... --logits <dir> --tau <t> --out <dir>   # masks_480.zip + cameras_hi.json (read by a2_b4_eval.py, sam_native_ends.py)

`--set`: rigid (derived/rigid/b4_inputs, prompts masks_coarse.zip, base derived/rigid/sam/masks_sam.zip), or `--b4-inputs <folder> [--prompts masks_focus.zip] [--masks masks_sam_leg.zip]` for a foot set.
The threshold mask is `clean(logit > tau, prompt)` restricted to `GROW_PX` around the base mask (what the chain's paper filter removed stays removed).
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

VIEWS = ('top', 'medial', 'lateral')
GROW_PX = 3                                   # a threshold mask is kept within this distance of the base mask (480 x 640 frame)


def clean(mask, coarse):
    """Components touching the prompt mask, small holes filled (`segment_sam_leg.clean`)."""
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    for k in range(1, count):
        component = labels == k
        if (component & coarse).any():
            keep |= component
    h, w = keep.shape
    padded = np.pad(~keep, 1, constant_values=True).astype(np.uint8)
    cv2.floodFill(padded, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 2)
    return keep | (padded[1:-1, 1:-1] == 1)


def mask_at(logit, tau, coarse, base, grow_px=GROW_PX):
    """The mask of threshold `tau`: clean(logit > tau & near the base mask, prompt)."""
    near = cv2.dilate(base.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1,) * 2)) > 0
    return clean((logit > tau) & near, coarse)


def read_zip_masks(path, keys):
    z = zipfile.ZipFile(path)
    return {k: cv2.imdecode(np.frombuffer(z.read(f'{k}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for k in keys}


def read_logits(logits_dir, keys):
    z = zipfile.ZipFile(Path(logits_dir) / 'logits_480.zip')
    import io
    return {k: np.load(io.BytesIO(z.read(f'{k}.npy'))).astype(np.float32) for k in keys}


def set_paths(a):
    """(b4-inputs folder, prompt zip, base-mask zip) of the data set."""
    data = Path(a.data)
    if a.set == 'rigid':
        return data / 'derived/rigid/b4_inputs', 'masks_coarse.zip', data / 'derived/rigid/sam/masks_sam.zip'
    inputs = data / a.b4_inputs
    return inputs, a.prompts, inputs / a.masks


def load_set(a):
    inputs, prompts, base_zip = set_paths(a)
    cams = json.loads((inputs / 'cameras.json').read_text())['cameras']
    groups = [g for g in sorted(cams) if not a.groups or g in a.groups]
    keys = [f'{g}/{v}' for g in groups for v in VIEWS]
    return cams, groups, keys, read_zip_masks(inputs / prompts, keys), read_zip_masks(base_zip, keys)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ check
def cmd_check(a):
    cams, groups, keys, coarse, base = load_set(a)
    logits = read_logits(a.logits, keys)
    rows = {}
    for k in keys:
        m0 = mask_at(logits[k], 0.0, coarse[k], base[k])
        raw = logits[k] > 0
        rows[k] = dict(iou_clean_vs_base=float((m0 & base[k]).sum() / max((m0 | base[k]).sum(), 1)), iou_raw_vs_base=float((raw & base[k]).sum() / max((raw | base[k]).sum(), 1)),
                       pixels_differ=int((m0 != base[k]).sum()), logit_min=float(logits[k].min()), logit_max=float(logits[k].max()),
                       boundary_logit_gradient=float(np.median(boundary_gradient(logits[k], base[k]))))
    v = np.array([r['iou_clean_vs_base'] for r in rows.values()])
    summ = dict(n_views=len(rows), iou_min=float(v.min()), iou_median=float(np.median(v)), views_below_0p98=[k for k, r in rows.items() if r['iou_clean_vs_base'] < 0.98],
                boundary_logit_gradient_median=float(np.median([r['boundary_logit_gradient'] for r in rows.values()])))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / 'check.json').write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ, indent=1))


def boundary_gradient(logit, mask):
    """|gradient| of the logit (per pixel) at the boundary pixels of the mask."""
    gy, gx = np.gradient(cv2.GaussianBlur(logit, (0, 0), 1.0))
    g = np.hypot(gx, gy)
    b = mask & (cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    return g[b]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ rigid
def cmd_rigid(a):
    from b4_run_c5 import camera_from_entry
    from direct_measure.exact_edge import ExactEdge
    from rigid_b4_eval import kind_of, offsets_at
    a.set = 'rigid'
    a.groups = None
    cams, groups, keys, coarse, base = load_set(a)
    logits = read_logits(a.logits, keys)
    fit = json.loads((Path(a.data) / 'derived/rigid/eval/rigid_eval_sam.json').read_text())['groups']
    taus = np.round(np.arange(a.taus[0], a.taus[1] + 1e-9, a.taus[2]), 4)
    rows = {}                                                              # tau -> view key -> dict(delta_mm, lr, tb, extra_area_frac)
    for g in groups:
        kind = kind_of(g)
        pose = fit[g]['fit']['pose']
        p = (pose[0], pose[1], np.radians(pose[2]))
        cam_list = [camera_from_entry(cams[g][v]) for v in VIEWS]
        for t in taus:
            sils = []
            for v in VIEWS:
                k = f'{g}/{v}'
                m = mask_at(logits[k], float(t), coarse[k], base[k])
                s = ExactEdge(m)
                sils.append(s)
            res = offsets_at(cam_list, sils, kind, p)['views']
            for v in VIEWS:
                rows.setdefault(float(t), {})[f'{g}/{v}'] = dict(delta_mm=res[v]['delta_mm'], lr=res[v]['by_edge']['lr_edges']['delta_mm'], tb=res[v]['by_edge']['tb_edges']['delta_mm'],
                                                                 extra_area_frac=res[v]['extra_area_frac'])
        print(g, flush=True)
    t0 = float(taus[np.argmin(np.abs(taus))])
    usable = [k for k, r in rows[t0].items() if r['extra_area_frac'] < 0.01]            # the shadow failures of the earlier report, judged at tau = 0
    curve = {t: float(np.mean([r[k]['delta_mm'] for k in usable])) for t, r in rows.items()}
    lr = {t: float(np.nanmean([r[k]['lr'] if r[k]['lr'] is not None else np.nan for k in usable])) for t, r in rows.items()}
    tb = {t: float(np.nanmean([r[k]['tb'] if r[k]['tb'] is not None else np.nan for k in usable])) for t, r in rows.items()}
    sd = {t: float(np.std([r[k]['delta_mm'] for k in usable], ddof=1)) for t, r in rows.items()}
    tau_star = zero_crossing(sorted(curve), [curve[t] for t in sorted(curve)])
    # per view: the tau that zeroes its own delta, and leave-one-object-out
    per_view_tau = {k: zero_crossing(sorted(rows), [rows[t][k]['delta_mm'] for t in sorted(rows)]) for k in usable}
    objects = sorted({kind_of(k.split('/')[0]) for k in usable})
    loo = {}
    for ob in objects:
        train = [k for k in usable if kind_of(k.split('/')[0]) != ob]
        test = [k for k in usable if kind_of(k.split('/')[0]) == ob]
        ts = zero_crossing(sorted(rows), [float(np.mean([rows[t][k]['delta_mm'] for k in train])) for t in sorted(rows)])
        t_near = min(rows, key=lambda t: abs(t - ts)) if ts is not None else None
        loo[ob] = dict(tau_train=ts, delta_test_at_tau=float(np.mean([rows[t_near][k]['delta_mm'] for k in test])) if t_near is not None else None, n_test=len(test))
    out = dict(taus=[float(t) for t in taus], usable=usable, n_usable=len(usable), delta_mean=curve, delta_sd=sd, lr_mean=lr, tb_mean=tb, tau_star=tau_star, delta_at_zero=curve[t0],
               per_view_tau={k: v for k, v in per_view_tau.items()}, per_view_tau_sd=float(np.nanstd([v for v in per_view_tau.values() if v is not None], ddof=1)), leave_one_object_out=loo, rows=rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / 'rigid_tau.json').write_text(json.dumps(out, indent=1))
    L = [f'# SAM threshold on the rigid objects ({len(usable)} usable views)', '', 'delta in mm per side, negative = mask thin (exact distance to the model outline).', '', '| tau | delta mean | SD | left-right | top-bottom |', '|---|---|---|---|---|']
    L += [f'| {t:+.2f} | {curve[t]:+.2f} | {sd[t]:.2f} | {lr[t]:+.2f} | {tb[t]:+.2f} |' for t in sorted(curve)]
    L += ['', f'tau* (mean delta = 0): {tau_star}; delta at tau = 0: {curve[t0]:+.2f}; SD over views of the tau that zeroes a view: {out["per_view_tau_sd"]:.2f}', '', 'Leave one object out (tau from the other three, delta of the left-out object):', '',
          '| left out | tau (train) | delta (test) | views |', '|---|---|---|---|']
    L += [f"| {ob} | {d['tau_train']} | {d['delta_test_at_tau']} | {d['n_test']} |" for ob, d in loo.items()]
    (Path(a.out) / 'rigid_tau.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


def zero_crossing(xs, ys):
    """x where the piecewise-linear curve crosses 0 (the first crossing from the left), None if it does not."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    for i in range(len(xs) - 1):
        if np.isfinite(ys[i]) and np.isfinite(ys[i + 1]) and ys[i] == 0:
            return float(xs[i])
        if np.isfinite(ys[i]) and np.isfinite(ys[i + 1]) and ys[i] * ys[i + 1] < 0:
            return float(xs[i] - ys[i] * (xs[i + 1] - xs[i]) / (ys[i + 1] - ys[i]))
    return None


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ apply
def cmd_apply(a):
    cams, groups, keys, coarse, base = load_set(a)
    logits = read_logits(a.logits, keys)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(out / 'masks_480.zip', 'w', zipfile.ZIP_DEFLATED)
    rows = {}
    for k in keys:
        m = mask_at(logits[k], a.tau, coarse[k], base[k])
        z.writestr(f'{k}.png', cv2.imencode('.png', m.astype(np.uint8) * 255)[1].tobytes())
        g = boundary_gradient(logits[k], base[k])
        rows[k] = dict(area_change_px=int(m.sum()) - int(base[k].sum()), boundary_logit_gradient_median=float(np.median(g)), iou_vs_base=float((m & base[k]).sum() / max((m | base[k]).sum(), 1)))
    z.close()
    (out / 'cameras_hi.json').write_text(json.dumps(dict(convention='the 480 x 640 frame of the chain', cameras={g: cams[g] for g in groups})))
    (out / 'threshold_views.json').write_text(json.dumps(dict(tau=a.tau, grow_px=GROW_PX, views=rows), indent=1))
    print(f'tau {a.tau:+.2f}: {len(keys)} masks, median area change {np.median([r["area_change_px"] for r in rows.values()]):+.0f} px')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('check', 'rigid', 'apply'):
        p = sub.add_parser(name)
        p.add_argument('--data', required=True)
        p.add_argument('--logits', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--set', default='rigid')
        p.add_argument('--b4-inputs', default='derived/c5/b4_inputs')
        p.add_argument('--prompts', default='masks_focus.zip')
        p.add_argument('--masks', default='masks_sam_leg.zip')
        p.add_argument('--groups', nargs='*', default=None)
        if name == 'rigid':
            p.add_argument('--taus', nargs=3, type=float, default=[-3.0, 3.0, 0.25], metavar=('FIRST', 'LAST', 'STEP'))
        if name == 'apply':
            p.add_argument('--tau', type=float, required=True)
    a = ap.parse_args()
    {'check': cmd_check, 'rigid': cmd_rigid, 'apply': cmd_apply}[a.cmd](a)


if __name__ == '__main__':
    main()
