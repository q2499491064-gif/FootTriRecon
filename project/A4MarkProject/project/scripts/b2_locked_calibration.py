"""B2 locked calibration: pooled intrinsics first, per-view extrinsics under fixed intrinsics, single-group fits alongside.

Pipeline (one board model per pass; ``--board rigid | block_free | block_free_prior | all``):

* rigid            : the printed positions of the four diamonds are exact;
* block_free       : each diamond is rigid but has a free in-plane offset / rotation (prior 3 mm, 1.5 deg), TL is the gauge;
* block_free_prior : the same with the prior 0.5 mm, 0.3 deg (scatter of the offsets between groups, steel-ruler check).
  Block priors are meant in the scale of the reported parameter std (calibrate.calibrate, ``prior_scale``).


1. Pooled calibration per digital-zoom setting (same phone, same zoom, all views of the primary groups): the four
   distortion models are fitted, scored by leave-one-diamond-out held-out error and selected by the fixed rule of
   ``calibrate.select_model`` (simplest within 3 % of the best; "indistinguishable" -> pinhole).
2. Primary result: the pooled intrinsics (K, distortion, block offsets) are held fixed and the pose of every view of every
   group is re-estimated (``fit_poses_fixed_intrinsics``), with the formal pose covariance and the camera height above the
   board plane including the propagated uncertainty of the intrinsics.
3. Alongside: the free single-group calibration of every group with >= 3 views. When its held-out folds are not converged
   or disagree on fx (> 5 %) the models are indistinguishable and it falls back to radial1 (pooled fit has distortion) or
   pinhole, regularised by the pooled intrinsics of the other groups of the same zoom (leave-one-group-out).

Numerics are deterministic: the solver runs to convergence (see calibrate.SOLVER), threads are limited to one.

    python scripts/b2_locked_calibration.py --detections <b1 dir> --manifest <manifest.json> --output <new dir> [--jobs 4]
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from calibrate_new_board_batch import LANDSCAPE_SIZE, brief, load_group, to_landscape  # noqa: E402
from reconstruction.marked_a4_v2 import calibrate as cal  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv, environment_stamp  # noqa: E402

cv2.setNumThreads(1)
PRIOR_SIGMAS = dict(fx_rel_sigma=0.01, pp_sigma_px=25.0, dist_sigma=0.05)
STATE = {}


def _init_state(state):
    """Pool initializer: with the 'spawn' start method (Windows) workers do not inherit the parent's STATE."""
    STATE.update(state)
BOARDS = dict(rigid=dict(block_free=False),
              block_free=dict(block_free=True, block_prior=(3.0, 1.5)),
              block_free_prior=dict(block_free=True, block_prior=(0.5, 0.3)))
BOARD_NAMES = dict(rigid='刚性板', block_free='块间自由（先验 3 mm / 1.5°）', block_free_prior='块间自由 + 先验（0.5 mm / 0.3°）')


def zoom_key(group):
    return tuple(sorted({round(z, 4) for z in group['digital_zoom_by_view'].values()}))


HYPOTHESIS_AMBIGUITY = 0.05      # relative RMS difference below which the rotation of a portrait view cannot be told


def landscape_pool_fits(manifest, detections):
    """Per zoom: radial1 fit of the primary groups that have no portrait view (their frames are unambiguous)."""
    pools = {}
    for group in manifest['groups']:
        obs = load_group(detections, group)
        if group['role'] != 'primary' or not obs or any(o['image_size_wh'][0] < o['image_size_wh'][1] for o in obs):
            continue
        if {tuple(o['image_size_wh']) for o in obs} != {LANDSCAPE_SIZE}:
            continue
        pools.setdefault(zoom_key(group), []).extend(obs)
    return {zoom: cal.calibrate(obs, LANDSCAPE_SIZE, model='radial1', heldout=False) for zoom, obs in pools.items() if len(obs) >= 3}


def choose_hypothesis(portrait_views, fit):
    """Rotation of the portrait views of one group (cw / ccw): lower mean RMS of the per-view poses under the fixed
    intrinsics ``fit`` of the landscape views. Rotating by +-90 deg differs by a 180 deg roll about the image centre,
    which the free pose absorbs except for the principal-point offset, so the RMS often differs by only a few percent:
    the choice is then flagged ambiguous."""
    k, dist = np.array(fit['K']), np.array(fit['distortion'])
    scores = {}
    for hyp in ('cw', 'ccw'):
        poses = cal.fit_poses_fixed_intrinsics([to_landscape(o, hyp) for o in portrait_views], LANDSCAPE_SIZE, k, dist)
        scores[hyp] = float(np.mean([p['rms_px'] for p in poses])) if poses else float('inf')
    best = min(scores, key=scores.get)
    margin = abs(scores['cw'] - scores['ccw']) / min(scores.values())
    return best, scores, bool(margin < HYPOTHESIS_AMBIGUITY)


def prepare(detections, manifest):
    """-> {group_id: dict(role, zoom, obs (landscape frames), size_wh, hypothesis, hypothesis_rms, orientation_ambiguous)}"""
    landscape_fits = landscape_pool_fits(manifest, detections)
    prep = {}
    for group in manifest['groups']:
        gid = group['group_id']
        obs = load_group(detections, group)
        zoom = zoom_key(group)
        entry = dict(group_id=gid, role=group['role'], zoom=zoom, n_views_ok=len(obs), hypothesis=None,
                     hypothesis_rms=None, orientation_ambiguous=False, size_wh=None, obs=obs)
        portrait = [o for o in obs if o['image_size_wh'][0] < o['image_size_wh'][1]]
        if portrait:
            if zoom in landscape_fits:
                hyp, scores, ambiguous = choose_hypothesis(portrait, landscape_fits[zoom])
            else:
                hyp, scores, ambiguous = 'cw', None, True
            converted = []
            for o in obs:
                if o in portrait:
                    o = to_landscape(o, hyp)
                    o['orientation_ambiguous'] = ambiguous
                converted.append(o)
            entry.update(hypothesis=hyp, hypothesis_rms=scores, orientation_ambiguous=ambiguous, obs=converted)
        sizes = {tuple(o['image_size_wh']) for o in entry['obs']}
        entry['sizes'] = sorted(sizes)
        entry['size_wh'] = sizes.pop() if len(sizes) == 1 else None
        prep[gid] = entry
    return prep


def perturb(prep, pools, mode):
    """Numerical perturbations for the reproducibility test (never used for results): 'jitter' moves every landmark by
    N(0, 1e-3 px), 'reverse' reverses the order of the views of every group and of the groups in every pool."""
    if mode == 'jitter':
        rng = np.random.default_rng(12345)
        for e in prep.values():
            for o in e['obs']:
                for p in o['points']:
                    p['image_px'] = [p['image_px'][0] + rng.normal(0, 1e-3), p['image_px'][1] + rng.normal(0, 1e-3)]
    elif mode == 'reverse':
        for e in prep.values():
            e['obs'] = e['obs'][::-1]
        for zoom in pools:
            pools[zoom] = pools[zoom][::-1]
    return prep, pools


def pooled_sets(prep):
    """{zoom key: [(group_id, obs)]} for the primary groups with landscape frames of the standard size."""
    sets = {}
    for gid, e in prep.items():
        if e['role'] == 'primary' and e['obs'] and e['size_wh'] == LANDSCAPE_SIZE and e['zoom']:
            sets.setdefault(e['zoom'], []).append(gid)
    return sets


def tagged(prep, gids):
    """Landscape observations of the groups for a pooled fit; portrait views of undecidable rotation are left out."""
    out = []
    for gid in gids:
        for o in prep[gid]['obs']:
            if o.get('orientation_ambiguous'):
                continue
            oo = copy.deepcopy(o)
            oo['view'] = f"{gid}:{o['view']}"
            out.append(oo)
    return out


def run_task(task):
    kind, key, board = task
    bk = BOARDS[board]
    prep = STATE['prep']
    started = time.time()
    if kind == 'pooled':
        obs = tagged(prep, STATE['pools'][key])
        sel = cal.select_model(obs, LANDSCAPE_SIZE, fragile_fallback=False, **bk)
    elif kind == 'group':
        e = prep[key]
        sel = cal.select_model(e['obs'], e['size_wh'], **bk)
    elif kind == 'logo':      # leave-one-group-out pooled fit of the fallback model (no folds): the prior for one group
        gid, model = key
        zoom = prep[gid]['zoom']
        others = [g for g in STATE['pools'][zoom] if g != gid]
        fit = cal.calibrate(tagged(prep, others), LANDSCAPE_SIZE, model=model, heldout=False, **bk)
        return task, dict(fit=fit, seconds=time.time() - started)
    else:
        raise ValueError(kind)
    return task, dict(sel=sel, seconds=time.time() - started)


def block_array(fit):
    if not fit.get('block_free'):
        return None
    return np.array([[b['dx_mm'], b['dy_mm'], np.radians(b['dtheta_deg'])] for b in fit['block_offsets']])


def camera_height_with_intrinsics(obs, size_wh, fit, poses):
    """Camera height above the board plane: pose-only std (fixed intrinsics) and the part propagated from the intrinsics.

    The intrinsic part linearises C_z in the intrinsic parameters (finite differences of the re-estimated pose, one
    parameter at a time) and applies the covariance of the pooled fit.
    """
    names = fit['parameter_names']
    cov = np.array(fit['parameter_cov'])
    value = dict(fx=fit['fx'], fy=fit['fy'], cx=fit['cx'], cy=fit['cy'],
                 k1=fit['distortion'][0], k2=fit['distortion'][1], p1=fit['distortion'][2], p2=fit['distortion'][3])
    theta = np.array([value[n] for n in names], float)
    block = block_array(fit)

    def k_dist(th):
        d = dict(zip(names, th))
        k = np.array([[d['fx'], 0, d['cx']], [0, d['fy'], d['cy']], [0, 0, 1.0]])
        dist = np.zeros(5)
        for i, n in enumerate(('k1', 'k2', 'p1', 'p2')):
            dist[i] = d.get(n, 0.0)
        return k, dist

    out = []
    views = {o['view']: o for o in obs}
    for pose in poses:
        o = views[pose['view']]
        grad = np.zeros(len(theta))
        for i in range(len(theta)):
            step = max(abs(theta[i]) * 1e-4, 1e-4) if names[i] in ('fx', 'fy', 'cx', 'cy') else 1e-4
            heights = []
            for sign in (+1, -1):
                th = theta.copy()
                th[i] += sign * step
                k, dist = k_dist(th)
                heights.append(cal.fit_poses_fixed_intrinsics([o], size_wh, k, dist, block=block)[0]['camera_height_mm'])
            grad[i] = (heights[0] - heights[1]) / (2 * step)
        out.append(dict(view=pose['view'], height_std_intrinsics_mm=float(np.sqrt(max(grad @ cov @ grad, 0.0))),
                        height_gradient={n: float(g) for n, g in zip(names, grad)}))
    return out


def locked_extrinsics(prep, gid, fit, with_intrinsic_uncertainty=True):
    """Per-view poses of one group under the fixed pooled intrinsics (views of the standard size only)."""
    e = prep[gid]
    obs = [o for o in e['obs'] if tuple(o['image_size_wh']) == LANDSCAPE_SIZE]
    skipped = [o['view'] for o in e['obs'] if tuple(o['image_size_wh']) != LANDSCAPE_SIZE]
    if not obs:
        return dict(views=[], skipped_views=skipped)
    k = np.array(fit['K'])
    dist = np.array(fit['distortion'])
    block = block_array(fit)
    poses = cal.fit_poses_fixed_intrinsics(obs, LANDSCAPE_SIZE, k, dist, block=block)
    flagged = {o['view']: bool(o.get('orientation_ambiguous')) for o in obs}
    rotated = {o['view']: o.get('capture_orientation') for o in obs}
    for p in poses:
        p['orientation_ambiguous'] = flagged[p['view']]
        p['capture_orientation'] = rotated[p['view']]
    if with_intrinsic_uncertainty:
        extra = camera_height_with_intrinsics(obs, LANDSCAPE_SIZE, fit, poses)
        for p, x in zip(poses, extra):
            p.update(x)
            p['camera_height_total_std_mm'] = float(np.hypot(p['camera_height_std_mm'], x['height_std_intrinsics_mm']))
    return dict(views=poses, skipped_views=skipped)


def run_board(prep, pools, label, jobs, subset):
    bk = BOARDS[label]
    print(f'=== board model: {label}', flush=True)
    STATE.update(prep=prep, pools=pools)
    tasks = [('pooled', zoom, label) for zoom in pools]
    for gid, e in prep.items():
        if subset and gid not in subset:
            continue
        if e['n_views_ok'] >= 3 and e['size_wh'] is not None:
            tasks.append(('group', gid, label))
    results = {}
    with Pool(jobs, maxtasksperchild=1, initializer=_init_state, initargs=(dict(STATE),)) as pool:
        for task, res in pool.imap_unordered(run_task, tasks, chunksize=1):
            results[task[:2]] = res
            sel = res['sel']
            print(f"  {task[0]} {task[1]}: {sel['selected']} ({sel.get('status')}) {res['seconds']:.0f}s", flush=True)

    pooled = {}
    for zoom, gids in pools.items():
        sel = results[('pooled', zoom)]['sel']
        fit = sel['fits'][sel['selected']]
        pooled[zoom] = dict(groups=gids, n_views=len(tagged(prep, gids)), selection=sel, fit=fit)
        print(f"  POOLED {zoom}: {sel['selected']} fx {fit['fx']:.1f} status {sel['status']}", flush=True)

    # fallback for the indistinguishable single-group selections: leave-one-group-out pooled prior of the fallback model
    logo_tasks, fallback_of = [], {}
    for (kind, gid), res in results.items():
        if kind != 'group' or res['sel'].get('status') != 'indistinguishable':
            continue
        zoom = prep[gid]['zoom']
        pooled_model = pooled[zoom]['selection']['selected'] if zoom in pooled else 'pinhole'
        fallback_of[gid] = cal.FALLBACK_WITHOUT_DISTORTION if pooled_model == 'pinhole' else cal.FALLBACK_WITH_DISTORTION
        if zoom in pooled:
            logo_tasks.append(('logo', (gid, fallback_of[gid]), label))
    priors = {}
    with Pool(jobs, maxtasksperchild=1, initializer=_init_state, initargs=(dict(STATE),)) as pool:
        for task, res in pool.imap_unordered(run_task, logo_tasks, chunksize=1):
            gid, model = task[1]
            priors[gid] = {model: cal.intrinsics_prior(res['fit'], **PRIOR_SIGMAS)}
            priors[gid][model]['_logo_fit'] = res['fit']

    groups = {}
    for gid, e in prep.items():
        entry = dict(group_id=gid, role=e['role'], zoom=list(e['zoom']), n_views_ok=e['n_views_ok'],
                     size_wh=list(e['size_wh']) if e['size_wh'] else None, sizes=[list(s) for s in e['sizes']],
                     portrait_hypothesis=e['hypothesis'], hypothesis_rms=e['hypothesis_rms'],
                     orientation_ambiguous=e['orientation_ambiguous'])
        res = results.get(('group', gid))
        if res:
            sel = res['sel']
            if gid in fallback_of:
                model = fallback_of[gid]
                prior = {k: v for k, v in priors.get(gid, {}).get(model, {}).items() if not k.startswith('_')}
                sel = cal.resolve_fallback(sel, e['obs'], e['size_wh'], model, {model: prior} if prior else None, **bk)
                entry['fallback_prior_source'] = 'leave-one-group-out pooled fit of the same zoom' if prior else 'none'
            entry['selection'] = dict(
                selected=sel['selected'], status=sel.get('status'), rule_choice=sel.get('rule_choice'),
                fallback_model=sel.get('fallback_model'), fallback_prior_used=sel.get('fallback_prior_used'),
                fallback_reliability=sel.get('fallback_reliability'), heldout_by_model=sel.get('heldout_by_model'),
                rule=sel.get('rule'), reliability=sel.get('reliability'),
                indistinguishable_because=sel.get('indistinguishable_because'),
                fits={m: brief(f) for m, f in sel['fits'].items()},
                fold_summary={m: [dict(diamond=x['diamond'], fx=x['fx'], rms_px=x['rms_px'], converged=x['converged'], nfev=x['nfev'])
                                  for x in f['heldout']['folds']] for m, f in sel['fits'].items() if 'heldout' in f})
            entry['selected'] = sel['selected']
            entry['selected_fit'] = brief(sel['fits'][sel['selected']])
            entry['selected_fit_full'] = {k: v for k, v in sel['fits'][sel['selected']].items() if k != 'heldout'}
        if e['zoom'] in pooled:
            pf = pooled[e['zoom']]['fit']
            entry['locked'] = dict(zoom=list(e['zoom']), model=pf['model'], K=pf['K'], distortion=pf['distortion'][:4],
                                   block_offsets=pf.get('block_offsets'), **locked_extrinsics(prep, gid, pf))
            if entry.get('selected_fit'):
                entry['locked']['fx_single_vs_pooled'] = entry['selected_fit']['fx'] / pf['fx'] - 1.0
        groups[gid] = entry
        n = len((entry.get('locked') or {}).get('views', []))
        print(f"  {gid}: single {entry.get('selected')} ({(entry.get('selection') or {}).get('status')}), locked views {n}", flush=True)
    return dict(label=label, pooled=pooled, groups=groups, zoom_check=zoom_check(pooled))


def zoom_check(pooled):
    """Physical consistency of the pooled focal lengths of two digital zoom settings of the same phone: fx must scale with
    the zoom factor. Reported for the selected models and for every model fitted at both zooms."""
    zooms = sorted(pooled)
    if len(zooms) != 2:
        return None
    z1, z2 = zooms
    expected = z2[0] / z1[0]

    def one(fit1, fit2):
        ratio = fit2['fx'] / fit1['fx']
        sigma = float(np.hypot(fit1['parameter_std']['fx'] / fit1['fx'], fit2['parameter_std']['fx'] / fit2['fx']))
        dev = ratio / expected - 1.0
        return dict(ratio=float(ratio), deviation=float(dev), sigma=sigma, sigmas=float(dev / sigma), passed=bool(abs(dev) <= 2 * sigma))

    out = dict(expected_ratio=float(expected), zooms=[list(z1), list(z2)],
               selected=dict(models=[pooled[z1]['fit']['model'], pooled[z2]['fit']['model']], **one(pooled[z1]['fit'], pooled[z2]['fit'])),
               same_model={})
    f1, f2 = pooled[z1]['selection']['fits'], pooled[z2]['selection']['fits']
    for m in cal.MODELS:
        if m in f1 and m in f2 and 'error' not in f1[m] and 'error' not in f2[m]:
            out['same_model'][m] = one(f1[m], f2[m])
    return out


def to_json_pooled(pooled):
    out = {}
    for zoom, p in pooled.items():
        sel = p['selection']
        out[str(zoom)] = dict(
            groups=p['groups'], n_views=p['n_views'], selected=sel['selected'], status=sel.get('status'),
            heldout_by_model=sel.get('heldout_by_model'), rule=sel.get('rule'), reliability=sel.get('reliability'),
            indistinguishable_because=sel.get('indistinguishable_because'),
            fit={k: v for k, v in p['fit'].items() if k != 'heldout'},
            heldout_selected=p['fit'].get('heldout'),
            all_fits={m: brief(f) | dict(converged=f.get('converged'), nfev=f.get('nfev'),
                                         fold_fx=[x['fx'] for x in (f.get('heldout') or {}).get('folds', [])],
                                         fold_dispersion=(f.get('heldout') or {}).get('fx_dispersion'))
                      for m, f in sel['fits'].items() if 'error' not in f})
    return out


def locked_intrinsics(pooled):
    out = {}
    for zoom, p in pooled.items():
        f = p['fit']
        out[str(zoom)] = dict(zoom=list(zoom), size_wh=list(LANDSCAPE_SIZE), model=f['model'], K=f['K'],
                              distortion_k1_k2_p1_p2=f['distortion'][:4], block_offsets=f.get('block_offsets'),
                              parameter_std=f['parameter_std'], rms_px=f['rms_px'], n_views=f['n_views'],
                              groups=p['groups'], selection_status=p['selection'].get('status'),
                              heldout_by_model=p['selection'].get('heldout_by_model'))
    return out


def locked_extrinsics_json(groups):
    out = {}
    for gid, g in groups.items():
        if not g.get('locked'):
            continue
        out[gid] = dict(role=g['role'], zoom=g['locked']['zoom'], model=g['locked']['model'], skipped_views=g['locked']['skipped_views'],
                        portrait_hypothesis=g['portrait_hypothesis'],
                        views=[{k: v for k, v in view.items() if k != 'height_gradient'} for view in g['locked']['views']])
    return out


def _join(values, fmt):
    return ', '.join(format(v, fmt) for v in values)


def markdown(board_result):
    pooled, groups = board_result['pooled'], board_result['groups']
    label = board_result['label']
    board_name = BOARD_NAMES[label]
    lines = ['# B2 锁定标定（板模型：' + board_name + '）', '',
             '## 合并标定（同手机同 zoom，主结果）', '',
             '| zoom | 视图数 | 组数 | 选中模型 | 状态 | fx | cx | cy | k1 | k2 | fx std | RMS px | 各模型留出 RMS | 各模型折间 fx 离散 |',
             '|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for zoom, p in pooled.items():
        f, sel = p['fit'], p['selection']
        held = ' / '.join(m + ' %.2f' % v for m, v in sel['heldout_by_model'].items())
        disp = ' / '.join(m + ' %.1f%%' % ((r['fx_dispersion'] or 0) * 100) for m, r in sel['reliability'].items())
        lines.append('| %s | %d | %d | %s | %s | %.1f | %.1f | %.1f | %.4f | %.4f | %.1f | %.2f | %s | %s |' % (
            zoom, p['n_views'], len(p['groups']), sel['selected'], sel.get('status'), f['fx'], f['cx'], f['cy'],
            f['distortion'][0], f['distortion'][1], f['parameter_std']['fx'], f['rms_px'], held, disp))
    zc = board_result.get('zoom_check')
    if zc:
        s = zc['selected']
        lines += ['', '## 变焦比检验（同手机两档数字变焦，fx 之比应等于变焦比）', '',
                  '期望比值 %.4f（%s / %s）。判据：|偏差| ≤ 2σ（σ 由两个合并 fx 的形式标准差合成）。' % (
                      zc['expected_ratio'], zc['zooms'][1][0], zc['zooms'][0][0]), '',
                  '| 配对 | fx 比 | 偏差 | σ | 偏差/σ | 通过 |', '|---|---:|---:|---:|---:|---|',
                  '| 选中模型 %s / %s | %.4f | %+.2f%% | %.2f%% | %+.1f | %s |' % (
                      s['models'][1], s['models'][0], s['ratio'], 100 * s['deviation'], 100 * s['sigma'], s['sigmas'], '是' if s['passed'] else '**否**')]
        for m, v in zc['same_model'].items():
            lines.append('| 同模型 %s | %.4f | %+.2f%% | %.2f%% | %+.1f | %s |' % (
                m, v['ratio'], 100 * v['deviation'], 100 * v['sigma'], v['sigmas'], '是' if v['passed'] else '**否**'))
    lines += ['', '## 逐组：锁定外参（合并内参固定）与单组自由标定对照', '',
              '| 组 | role | 视图 | 锁定 RMS px | 相机高度 mm | 高度 std 仅位姿 | 高度 std 含内参 | 单组模型 | 单组状态 | 单组 fx | 与合并 fx 差 | 折间 fx 离散 |',
              '|---|---|---:|---|---|---|---|---|---|---:|---:|---|']
    for gid, g in groups.items():
        lk = g.get('locked') or {}
        views = lk.get('views', [])
        sel = g.get('selection') or {}
        sf = g.get('selected_fit')
        status = sel.get('status') or '—'
        if status == 'indistinguishable':
            status += '（回退 %s%s）' % (sel['fallback_model'], ' +先验' if sel.get('fallback_prior_used') else '')
        rel = sel.get('fallback_reliability') if sel.get('status') == 'indistinguishable' else (sel.get('reliability') or {}).get(sel.get('selected'))
        disp = '' if not rel or rel.get('fx_dispersion') is None else '%.1f%%' % (rel['fx_dispersion'] * 100)
        diff = lk.get('fx_single_vs_pooled')
        lines.append('| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            gid, g['role'], len(views), _join([v['rms_px'] for v in views], '.2f'),
            _join([v['camera_height_mm'] for v in views], '.0f'),
            _join([v['camera_height_std_mm'] for v in views], '.2f'),
            _join([v.get('camera_height_total_std_mm', float('nan')) for v in views], '.2f'),
            g.get('selected') or '—', status, '%.1f' % sf['fx'] if sf else '—',
            '%+.2f%%' % (diff * 100) if diff is not None else '—', disp))
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--detections', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--board', choices=tuple(BOARDS) + ('all',), default='all')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--only', nargs='*', help='restrict the single-group fits to these group ids (testing)')
    parser.add_argument('--perturb', choices=('none', 'jitter', 'reverse'), default='none',
                        help='numerical perturbation for the reproducibility test only')
    parser.add_argument('--allow-other-opencv', action='store_true')
    args = parser.parse_args()
    check_opencv(strict=not args.allow_other_opencv)
    if args.output.exists():
        parser.error('output must not exist')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    prep = prepare(args.detections, manifest)
    pools = pooled_sets(prep)
    prep, pools = perturb(prep, pools, args.perturb)
    for gid, e in prep.items():
        print(gid, e['role'], e['n_views_ok'], e['size_wh'], e['zoom'], e['hypothesis'], e['hypothesis_rms'],
              'AMBIGUOUS' if e['orientation_ambiguous'] else '', flush=True)
    args.output.mkdir(parents=True)
    (args.output / 'environment.json').write_text(json.dumps(dict(environment_stamp(), perturbation=args.perturb), indent=1), encoding='utf-8')
    boards = list(BOARDS) if args.board == 'all' else [args.board]
    for board in boards:
        result = run_board(prep, pools, board, args.jobs, set(args.only or []))
        d = args.output / board
        d.mkdir()
        (d / 'pooled.json').write_text(json.dumps(to_json_pooled(result['pooled']), indent=1), encoding='utf-8')
        (d / 'zoom_check.json').write_text(json.dumps(result['zoom_check'], indent=1), encoding='utf-8')
        (d / 'locked_intrinsics.json').write_text(json.dumps(locked_intrinsics(result['pooled']), indent=1), encoding='utf-8')
        (d / 'locked_extrinsics.json').write_text(json.dumps(locked_extrinsics_json(result['groups']), indent=1), encoding='utf-8')
        (d / 'groups.json').write_text(json.dumps(result['groups'], indent=1), encoding='utf-8')
        (d / 'summary.md').write_text(markdown(result), encoding='utf-8')
        print('wrote', d, flush=True)


if __name__ == '__main__':
    main()
