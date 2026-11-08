"""Per-group and pooled joint calibration on the new-board photos (B2).

Reads the per-image detections written by ``detect_new_board_batch.py`` and
``datasets/MarkA4photos-new/manifest.json``; writes calibration JSON files and a
Markdown summary into a fresh output directory. Originals are never touched.

    python scripts/calibrate_new_board_batch.py \
        --detections outputs/b1_detect_v1 \
        --manifest D:/LQQ/FootTriRecon/datasets/MarkA4photos-new/manifest.json \
        --output outputs/b2_calib_v1
"""
import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reconstruction.marked_a4_v2.calibrate import MODELS, calibrate, select_model  # noqa: E402
from reconstruction.marked_a4_v2.env import check_opencv, environment_stamp  # noqa: E402

LANDSCAPE_SIZE = (5712, 3213)


def to_landscape(obs, hypothesis):
    """Rotate a portrait observation's points into the landscape sensor frame.

    hypothesis 'cw'  : the stored portrait image is the landscape frame rotated clockwise
    hypothesis 'ccw' : ... rotated counter-clockwise
    """
    out = copy.deepcopy(obs)
    w_p, h_p = obs['image_size_wh']          # portrait: width 3213, height 5712
    w_l, h_l = h_p, w_p
    for p in out['points']:
        u, v = p['image_px']
        if hypothesis == 'cw':               # x = v ; y = h_l - 1 - u
            p['image_px'] = [v, h_l - 1 - u]
        else:                                # x = w_l - 1 - v ; y = u
            p['image_px'] = [w_l - 1 - v, u]
    out['image_size_wh'] = [w_l, h_l]
    out['capture_orientation'] = 'landscape(rotated)'
    return out


def load_group(det_dir, group):
    obs = []
    for view in ('top', 'medial', 'lateral'):
        name = group['group_id'].replace('/', '__') + f'__{view}.json'
        f = det_dir / name
        if not f.exists():
            continue
        o = json.loads(f.read_text(encoding='utf-8'))
        o['view'] = view
        if o['status'] == 'ok':
            obs.append(o)
    return obs


def calibrate_group(obs, models, fix_options):
    """Return dict with selected model + all fits; handles portrait/landscape mixes."""
    portrait = [o for o in obs if o['image_size_wh'][0] < o['image_size_wh'][1]]
    if not portrait:
        sizes = {tuple(o['image_size_wh']) for o in obs}
        if len(sizes) != 1:
            return dict(error=f'mixed image sizes {sorted(sizes)}')
        size = sizes.pop()
        selection = select_model(obs, size, candidates=models, **fix_options)
        return dict(size_wh=list(size), portrait_hypothesis=None, selection=selection)
    best = None
    for hyp in ('cw', 'ccw'):
        converted = [to_landscape(o, hyp) if o in portrait else o for o in obs]
        sizes = {tuple(o['image_size_wh']) for o in converted}
        if len(sizes) != 1:
            return dict(error=f'mixed image sizes after rotation {sorted(sizes)}')
        size = sizes.pop()
        selection = select_model(converted, size, candidates=models, **fix_options)
        chosen = selection.get('selected')
        score = selection['heldout_by_model'][chosen] if chosen else float('inf')
        if best is None or score < best[0]:
            best = (score, hyp, size, selection)
    _, hyp, size, selection = best
    return dict(size_wh=list(size), portrait_hypothesis=hyp, selection=selection)


def brief(fit):
    if fit is None or 'error' in fit:
        return None
    return dict(model=fit['model'], fx=fit['fx'], fy=fit['fy'], cx=fit['cx'], cy=fit['cy'],
                distortion=fit['distortion'][:4], std=fit['parameter_std'], rms_px=fit['rms_px'],
                rms_saddle_px=fit['rms_saddle_px'], rms_marker_corner_px=fit['rms_marker_corner_px'],
                heldout_rms_px=(fit.get('heldout') or {}).get('mean_rms_px'), n_views=fit['n_views'],
                n_points=fit['n_points'], block_free=fit.get('block_free'),
                block_offsets=fit.get('block_offsets'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--detections', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='*', default=list(MODELS))
    parser.add_argument('--block-free', action='store_true',
                        help='each diamond rigid with free in-plane offset/rotation relative to the others')
    parser.add_argument('--allow-other-opencv', action='store_true',
                        help='run with an OpenCV other than the pinned 4.10.0.84 (results then differ; for comparisons only)')
    args = parser.parse_args()
    check_opencv(strict=not args.allow_other_opencv)
    if args.output.exists():
        parser.error('output must not exist')
    args.output.mkdir(parents=True)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    results, rows = {}, []
    pooled_inputs = defaultdict(list)
    for group in manifest['groups']:
        gid = group['group_id']
        obs = load_group(args.detections, group)
        entry = dict(group_id=gid, role=group['role'], n_views_ok=len(obs),
                     digital_zoom=sorted({round(z, 4) for z in group['digital_zoom_by_view'].values()}),
                     focal_35mm=sorted({v for v in group['focal_35mm_by_view'].values() if v}))
        if len(obs) >= 3:
            res = calibrate_group(obs, args.models, dict(block_free=args.block_free))
            entry.update(res)
            sel = res.get('selection') or {}
            chosen = sel.get('selected')
            entry['selected'] = chosen
            entry['selected_fit'] = brief(sel['fits'][chosen]) if chosen else None
            rows.append(entry)
        else:
            entry['status'] = 'insufficient_views'
            # 2 views: diagnostic focal length only (square pixels, centred principal point)
            if len(obs) == 2:
                try:
                    sizes = {tuple(o['image_size_wh']) for o in obs}
                    size = sizes.pop()
                    fit = calibrate(obs, size, model='pinhole', fix_aspect=True, fix_principal=True, heldout=False)
                    entry['diagnostic_two_view_fit'] = brief(fit)
                except Exception as exc:
                    entry['diagnostic_two_view_fit'] = f'{type(exc).__name__}: {exc}'
            rows.append(entry)
        results[gid] = entry
        # pooled input: landscape-frame observations of primary groups only
        if group['role'] == 'primary' and len(obs) >= 1 and entry.get('size_wh') == list(LANDSCAPE_SIZE):
            hyp = entry.get('portrait_hypothesis')
            for o in obs:
                oo = to_landscape(o, hyp) if (hyp and o['image_size_wh'][0] < o['image_size_wh'][1]) else o
                oo = copy.deepcopy(oo)
                oo['view'] = f"{gid}:{o['view']}"
                key = tuple(entry['digital_zoom'])
                pooled_inputs[key].append(oo)
        print(gid, entry.get('selected'), entry.get('n_views_ok'),
              (entry.get('selected_fit') or {}).get('fx'), flush=True)

    pooled = {}
    for key, obs in pooled_inputs.items():
        if len(obs) < 3:
            continue
        sel = select_model(obs, LANDSCAPE_SIZE, candidates=args.models, block_free=args.block_free)
        chosen = sel['selected']
        pooled[str(key)] = dict(n_views=len(obs), selected=chosen, heldout_by_model=sel.get('heldout_by_model'),
                                fit=brief(sel['fits'][chosen]) if chosen else None,
                                all_fits={m: brief(f) for m, f in sel['fits'].items()})
        print('POOLED', key, chosen, pooled[str(key)]['fit']['fx'] if chosen else None, flush=True)

    (args.output / 'environment.json').write_text(json.dumps(environment_stamp(), indent=1), encoding='utf-8')
    (args.output / 'groups.json').write_text(json.dumps(results, indent=1), encoding='utf-8')
    (args.output / 'pooled.json').write_text(json.dumps(pooled, indent=1), encoding='utf-8')
    write_markdown(args.output / 'summary.md', rows, pooled)
    print('wrote', args.output)


def _rule_text(entry):
    rule = (entry.get('selection') or {}).get('rule')
    if not rule:
        return ''
    return f"{rule['margin_to_flip'] * 100:.1f}%" + (' 脆弱' if rule['fragile'] else '')


def write_markdown(path, rows, pooled):
    lines = ['## 逐组联合标定（共享内参，逐视图位姿）', '',
             '| 组 | role | 可用视图 | zoom | 选中模型 | fx | fy | cx | cy | k1 | k2 | RMS 全部 | RMS 鞍点 | RMS 角点 | 留出 RMS | fx 标准差 | 选择余量 | 竖拍旋转假设 |',
             '|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        fit = r.get('selected_fit')
        if not fit:
            lines.append(f"| {r['group_id']} | {r['role']} | {r['n_views_ok']} | {r['digital_zoom']} | — | | | | | | | | | | | | "
                         f"{r.get('status', r.get('error', ''))} |")
            continue
        d = fit['distortion']
        lines.append(
            f"| {r['group_id']} | {r['role']} | {r['n_views_ok']} | {r['digital_zoom']} | {fit['model']} | "
            f"{fit['fx']:.1f} | {fit['fy']:.1f} | {fit['cx']:.1f} | {fit['cy']:.1f} | {d[0]:.3f} | {d[1]:.3f} | "
            f"{fit['rms_px']:.2f} | {fit['rms_saddle_px']:.2f} | {fit['rms_marker_corner_px']:.2f} | "
            f"{(fit['heldout_rms_px'] or float('nan')):.2f} | {fit['std'].get('fx', float('nan')):.1f} | "
            f"{_rule_text(r)} | {r.get('portrait_hypothesis') or ''} |")
    lines += ['', '## 合并标定（同一 zoom 的 primary 组全部视图，单一内参）', '',
              '| zoom | 视图数 | 模型 | fx | fy | cx | cy | k1 | k2 | RMS | 留出 RMS | fx 标准差 | cy 标准差 |',
              '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, p in pooled.items():
        fit = p['fit']
        if not fit:
            continue
        d = fit['distortion']
        lines.append(f"| {key} | {p['n_views']} | {fit['model']} | {fit['fx']:.1f} | {fit['fy']:.1f} | {fit['cx']:.1f} | "
                     f"{fit['cy']:.1f} | {d[0]:.3f} | {d[1]:.3f} | {fit['rms_px']:.2f} | "
                     f"{(fit['heldout_rms_px'] or float('nan')):.2f} | {fit['std'].get('fx', float('nan')):.1f} | "
                     f"{fit['std'].get('cy', float('nan')):.1f} |")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
