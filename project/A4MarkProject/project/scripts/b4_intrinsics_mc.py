"""B4 with the uncertainty of the pooled intrinsics of a two-group zoom class (rule of the decision thread, 2026-10-19; see direct_measure/intrinsics_mc.py).

For the groups of a zoom class whose pooled calibration (frozen B2, ``scripts/b2_locked_calibration.py``) has a result and exactly two groups:

  1. nominal   the cameras (board poses re-solved from the B1 detections with the pooled intrinsics) and the masks of the 480 x 640 frame of the pooled calibration; B4 as always (MC + one-source-at-a-time),
  2. draws     N draws of (fx, fy, cx, cy, k1, k2, ...) from the covariance of the pooled fit; for every draw the board poses are re-solved with it, the masks are carried into the rectified frame of that
               draw (``reconstruction.marked_a4_v2_chain.rectified_frame.carry_mask``) and the B4 point estimates of FL and FW are taken (no MC: the estimate does not depend on it),
  3. controls  no change of geometry: the nominal masks carried into the frame of a draw and back, nominal cameras.  Their spread is the re-sampling noise that the term contains (upper bound: a double carry),
  4. the term  sigma_intrinsics(FL), sigma_intrinsics(FW) = standard deviation of the draws; it enters the nominal B4 record as ``apply_term`` writes it (non-shared sigma, flag ``zoom_class_small_n``).

The same draws are shared by the groups of the class (one calibration, one set of intrinsics).  ``--source-intrinsics`` is for a trial on already exported inputs: the masks of ``--inputs`` were made in the
frame of other intrinsics (e.g. the three-group pooled calibration), so the nominal masks are carried into the frame of the pooled calibration of this run as well.

    python scripts/b4_intrinsics_mc.py --data <FootTriRecon-data> --b2 <B2 output with rigid/pooled.json> --zoom "(1.2068,)" --groups people1/leftfoot/leftfoot3 people1/rightfoot/rightfoot3 \\
        --inputs derived/c5/v2/b4_inputs --source-intrinsics <data>/derived/b1_b2_locked/rigid/locked_intrinsics.json --out <dir> [--draws 40] [--controls 8] [--seed 11] [--workers 4]

Writes <out>/intrinsics_mc.json (status, nominal, draws, term per group and variant) and <out>/direct_measurements_intrinsics.json (the nominal B4 records with the term applied).
Diagnostic variants (same machinery, a subset of the parameters drawn): ``distortion`` = k1, k2 only, ``focal`` = fx, fy only; the term of the rule is ``all``.
"""
import argparse
import json
import math
import os
import sys
import time
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b4_run_c5 as b4  # noqa: E402
from calibrate_new_board_batch import to_landscape  # noqa: E402
from direct_measure import intrinsics_mc as imc  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2_chain import rectified_frame as rf  # noqa: E402

VIEWS = b4.VIEWS
LANDSCAPE = (rf.LANDSCAPE_WIDTH, 3213)
SUBSETS = {'all': None, 'distortion': ('k1', 'k2'), 'focal': ('fx', 'fy')}


def jload(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def jdump(obj, path):
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=1, default=float)


def observations(det_dir, group, hypothesis):
    """Board detections of the three views of a group, in the landscape sensor frame (portrait views rotated with the hypothesis of the chain)."""
    out = []
    for v in VIEWS:
        o = jload(os.path.join(det_dir, group.replace('/', '__') + f'__{v}.json'))
        o['view'] = v
        if o['image_size_wh'][0] < o['image_size_wh'][1]:
            o = to_landscape(o, hypothesis)
        if tuple(o['image_size_wh']) != LANDSCAPE:
            raise ValueError(f'{group}/{v}: image size {o["image_size_wh"]}, expected {LANDSCAPE}')
        out.append(o)
    return out


def intrinsics_of(entry):
    """(K, k1 k2 p1 p2) of the pooled fit of a class (the fit record of pooled.json, with its parameter covariance)."""
    fit = entry['fit']
    k, dist = imc.intrinsics_from_vector(fit, [], [])
    return k, dist


def write_inputs(folder, base_cams, info, views, cams_by_group, masks):
    """B4 input folder (the layout of derived/c5/v2/b4_inputs) for the given groups."""
    os.makedirs(folder, exist_ok=True)
    groups = sorted(cams_by_group)
    cams = {k: v for k, v in base_cams.items() if k != 'cameras'}
    cams['cameras'] = cams_by_group
    jdump(cams, os.path.join(folder, 'cameras.json'))
    jdump({g: info[g] for g in groups}, os.path.join(folder, 'groups.json'))
    jdump({k: v for k, v in views.items() if k.rsplit('/', 1)[0] in groups}, os.path.join(folder, 'masks_sam_leg_views.json'))
    with zipfile.ZipFile(os.path.join(folder, 'masks_sam_leg.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
        for key, m in masks.items():
            z.writestr(key, cv2.imencode('.png', m)[1].tobytes())


def frame_of(k, dist, groups_obs):
    """Poses of every group/view with intrinsics (k, dist): {group: {view: pose}}."""
    out = {}
    for g, obs in groups_obs.items():
        poses = cal.fit_poses_fixed_intrinsics(obs, LANDSCAPE, k, dist)
        out[g] = {p['view']: p for p in poses}
    return out


def build_variant(k, dist, poses, masks_src, k_src, d_src, a):
    """Cameras and masks of the frame of (k, dist): masks carried from the frame of (k_src, d_src) (None: the masks already are in this frame)."""
    cams, masks = {}, {}
    for g, by_view in poses.items():
        for v, p in by_view.items():
            cams.setdefault(g, {})[v] = rf.camera_entry(k, p['rvec'], p['tvec_mm'], a)
            m = masks_src[f'{g}/{v}.png']
            masks[f'{g}/{v}.png'] = m if k_src is None else rf.carry_mask(m, k_src, d_src, k, dist, a)
    return cams, masks


CTX = {}


def _init(ctx):
    CTX.update(ctx)


def b4_job(args):
    """One B4 run of ``b4_run_c5.run_group`` -> (tag, group, status)."""
    tag, job = args
    return tag, job[1], b4.run_group(job)[1]


def b4_jobs(tag, data, inputs, out_dir, groups, mc, components, fx_rel):
    os.makedirs(out_dir, exist_ok=True)
    return [(tag, (data, g, mc, 0.4, None, out_dir, components, None, fx_rel, 'sam', None, False, inputs, None, False)) for g in groups]


def frame_worker(spec):
    """One frame of the Monte Carlo of the intrinsics: kind 'draw' (poses re-solved with the drawn intrinsics, masks carried from the source frame) or 'control' (nominal cameras, nominal masks carried to the
    frame of the draw and back); writes its B4 inputs and takes the B4 point estimates of FL and FW (mc 0).  -> (tag, pose summary or error, [(tag, group, status)])"""
    c = CTX
    tag, kind, k, dist = spec['tag'], spec['kind'], spec['K'], spec['dist']
    summary = {}
    try:
        if kind == 'draw':
            poses = frame_of(k, dist, c['obs'])
            cams, masks = build_variant(k, dist, poses, c['src_masks'], c['k_src'], c['d_src'], c['a'])
            summary = {g: {v: dict(rms_px=float(p['rms_px']), height_change_mm=float(p['camera_height_mm'] - c['poses_nom'][g][v]['camera_height_mm'])) for v, p in by.items()} for g, by in poses.items()}
        else:
            cams = c['cams_nom']
            masks = {key: rf.carry_mask(rf.carry_mask(m, c['k_nom'], c['d_nom'], k, dist, c['a']), k, dist, c['k_nom'], c['d_nom'], c['a']) for key, m in c['masks_nom'].items()}
    except Exception as exc:                                                    # a draw whose pose fit fails is counted, not hidden
        return tag, dict(error=repr(exc)), []
    folder = os.path.join(c['out'], 'inputs', tag)
    write_inputs(folder, c['base_cams'], c['info_nom'], c['views'], cams, masks)
    return tag, summary, [b4_job(j) for j in b4_jobs(tag, c['data'], folder, os.path.join(c['out'], 'b4', tag), c['groups'], 0, False, c['fx_rel'])]


def estimates(out_dir, groups):
    """{group: {'FL': estimate, 'FW': estimate, 'bounds_only': {'FL': bool, 'FW': bool}, 'record': ...}} from the B4 files of a run.  A bounds-only quantity may have no point value (NaN); a group with an
    error, or a non-finite estimate that is not bounds-only, is left out."""
    res = {}
    for g in groups:
        r = jload(os.path.join(out_dir, g.replace('/', '__') + '.json'))
        if 'error' in r:
            continue
        d = r['direct']
        bounds_only = {q: bool(d[q]['bounds_only']) for q in imc.QUANTITIES}
        vals = {q: (float('nan') if d[q]['estimate'] is None else float(d[q]['estimate'])) for q in imc.QUANTITIES}
        if all(math.isfinite(vals[q]) or bounds_only[q] for q in imc.QUANTITIES):
            res[g] = dict(vals, bounds_only=bounds_only, record=r)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--b2', required=True, help='B2 output folder with rigid/pooled.json (the frozen pooled calibration of the class)')
    ap.add_argument('--zoom', required=True, help='key of the class in pooled.json, e.g. "(1.2068,)"')
    ap.add_argument('--groups', nargs='+', required=True)
    ap.add_argument('--inputs', default='derived/c5/v2/b4_inputs', help='B4 inputs with the masks (relative to --data or absolute)')
    ap.add_argument('--detections', default=None, help='B1 detections folder (default <data>/derived/b1_b2_locked/detections)')
    ap.add_argument('--source-intrinsics', default=None, help='locked_intrinsics.json of the calibration whose frame the masks of --inputs are in (trial on exported inputs); default: the masks are in the nominal frame')
    ap.add_argument('--source-zoom', default=None, help='key in --source-intrinsics (default --zoom)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--draws', type=int, default=40)
    ap.add_argument('--controls', type=int, default=8)
    ap.add_argument('--seed', type=int, default=11)
    ap.add_argument('--mc', type=int, default=40, help='MC draws of the nominal B4 run')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--variants', nargs='*', default=['all', 'distortion', 'focal'], choices=sorted(SUBSETS))
    a = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    inputs = a.inputs if os.path.isabs(a.inputs) else os.path.join(a.data, a.inputs)
    det_dir = a.detections or os.path.join(a.data, 'derived', 'b1_b2_locked', 'detections')

    pooled = jload(os.path.join(a.b2, 'rigid', 'pooled.json'))[a.zoom]
    status = imc.zoom_class_status(len(pooled['groups']), pooled['selected'])
    status['zoom'] = a.zoom
    status['groups_in_pooled_calibration'] = pooled['groups']
    status['model'] = pooled['selected']
    print('class', a.zoom, status, flush=True)
    if not status['intrinsics_term']:
        jdump(dict(status=status), os.path.join(a.out, 'intrinsics_mc.json'))
        print('no intrinsics term for this class (status %s)' % status['status'])
        return status
    if pooled.get('status') == 'zoom_tied' or pooled.get('tie'):
        raise SystemExit('the pooled fit of this class is tied to another class (zoom_tied): the covariance of the tied fit is not in pooled.json; the term is for classes with their own pooled fit')
    fit = pooled['fit']
    k_nom, d_nom = intrinsics_of(pooled)
    fx_rel = float(fit['parameter_std']['fx'] / fit['fx'])

    info = jload(os.path.join(inputs, 'groups.json'))
    base_cams = jload(os.path.join(inputs, 'cameras.json'))
    views = jload(os.path.join(inputs, 'masks_sam_leg_views.json'))
    a_mat = np.array(next(iter(info.values()))['frame']['resize']['matrix'], float)
    if not np.allclose(a_mat, rf.resize_matrix(), atol=1e-9):
        raise SystemExit('the resize of the exported frame is not the resize of rectified_frame')
    zin = zipfile.ZipFile(os.path.join(inputs, 'masks_sam_leg.zip'))
    src_masks = {f'{g}/{v}.png': cv2.imdecode(np.frombuffer(zin.read(f'{g}/{v}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) for g in a.groups for v in VIEWS}
    if a.source_intrinsics:
        src = jload(a.source_intrinsics)[a.source_zoom or a.zoom]
        k_src, d_src = np.array(src['K'], float), np.array(src['distortion_k1_k2_p1_p2'], float)
    else:
        k_src = d_src = None
    obs = {g: observations(det_dir, g, info[g]['portrait_hypothesis']) for g in a.groups}

    # --- nominal -----------------------------------------------------------------------------------------------------------------------------------
    poses_nom = frame_of(k_nom, d_nom, obs)
    cams_nom, masks_nom = build_variant(k_nom, d_nom, poses_nom, src_masks, k_src, d_src, a_mat)
    info_nom = json.loads(json.dumps(info))
    for g in a.groups:
        for v in VIEWS:
            info_nom[g]['views'][v]['camera_height_std_mm'] = float(poses_nom[g][v]['camera_height_std_mm'])
    write_inputs(os.path.join(a.out, 'inputs', 'nominal'), base_cams, info_nom, views, cams_nom, masks_nom)

    draw_sets = {name: imc.draw_intrinsics(fit, a.draws, a.seed, SUBSETS[name]) for name in a.variants}
    specs = [dict(tag=f'{name}_{i:02d}', kind='draw', K=dr['K'], dist=dr['dist']) for name, draws in draw_sets.items() for i, dr in enumerate(draws)]
    control_tags = [f'control_{i:02d}' for i in range(min(a.controls, a.draws))]
    specs += [dict(tag=t, kind='control', K=dr['K'], dist=dr['dist']) for t, dr in zip(control_tags, draw_sets[a.variants[0]])]
    ctx = dict(obs=obs, src_masks=src_masks, k_src=k_src, d_src=d_src, a=a_mat, poses_nom=poses_nom, cams_nom=cams_nom, masks_nom=masks_nom, k_nom=k_nom, d_nom=d_nom, base_cams=base_cams,
               info_nom=info_nom, views=views, data=a.data, out=a.out, groups=a.groups, fx_rel=fx_rel)
    with Pool(a.workers, initializer=_init, initargs=(ctx,)) as pool:
        nominal_jobs = [pool.apply_async(b4_job, (j,)) for j in b4_jobs('nominal', a.data, os.path.join(a.out, 'inputs', 'nominal'), os.path.join(a.out, 'b4', 'nominal'), a.groups, a.mc, True, fx_rel)]
        frames = pool.map(frame_worker, specs, chunksize=1)
        nominal_status = [r.get() for r in nominal_jobs]
    pose_check = {tag: summary for tag, summary, _ in frames}
    statuses = [s for _, _, ss in frames for s in ss] + nominal_status
    bad = [s for s in statuses if s[2] not in ('ok', 'cached')] + [t for t, summary, _ in frames if 'error' in summary]
    print('B4 runs', len(statuses), 'not ok', len(bad), flush=True)

    # --- the term ----------------------------------------------------------------------------------------------------------------------------------
    nominal = estimates(os.path.join(a.out, 'b4', 'nominal'), a.groups)
    result = dict(status=status, zoom=a.zoom, n_draws_requested=a.draws, seed=a.seed, fx_rel_sigma_used=fx_rel, source_frame='nominal' if k_src is None else 'other_calibration',
                  nominal_intrinsics=dict(K=np.asarray(k_nom).tolist(), distortion=np.asarray(d_nom).tolist(), parameter_std=fit['parameter_std']), groups={}, pose_check=pose_check)
    updated = {}
    for g in a.groups:
        if g not in nominal or any(nominal[g]['bounds_only'].values()) or not all(math.isfinite(nominal[g][q]) for q in imc.QUANTITIES):
            result['groups'][g] = dict(error='nominal B4 run gave no usable FL/FW (error, non-finite or bounds-only): the group has no point estimate to put a term on')
            continue
        nom = {q: nominal[g][q] for q in imc.QUANTITIES}
        entry = dict(nominal=nom, variants={})
        controls = [estimates(os.path.join(a.out, 'b4', t), [g]).get(g) if os.path.exists(os.path.join(a.out, 'b4', t, g.replace('/', '__') + '.json')) else None for t in control_tags]
        controls = [{q: c[q] for q in imc.QUANTITIES} for c in controls if c]
        for name in a.variants:
            vals = []
            for i in range(a.draws):
                tag = f'{name}_{i:02d}'
                if not os.path.exists(os.path.join(a.out, 'b4', tag, g.replace('/', '__') + '.json')):
                    continue
                e = estimates(os.path.join(a.out, 'b4', tag), [g]).get(g)
                if e:
                    vals.append(dict(FL=e['FL'], FW=e['FW'], bounds_only=e['bounds_only'], index=i, params=draw_sets[name][i]['params']))
            term = imc.term_from_draws(nom, vals, controls)
            entry['variants'][name] = dict(term=term, n_failed=a.draws - len(vals), draws=vals)
        entry['controls'] = controls
        result['groups'][g] = entry
        rec = nominal[g]['record']
        updated[g] = imc.apply_term(rec['direct'], entry['variants']['all']['term'], status) if 'all' in a.variants else rec['direct']
        rec_out = dict(rec)
        rec_out['direct'] = updated[g]
        updated[g] = rec_out
    jdump(result, os.path.join(a.out, 'intrinsics_mc.json'))
    jdump(updated, os.path.join(a.out, 'direct_measurements_intrinsics.json'))
    print('done in %.0f s' % (time.time() - t0))
    return result


if __name__ == '__main__':
    main()
