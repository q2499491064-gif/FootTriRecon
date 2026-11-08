"""Re-segmentation of the SAM views with a low score or a contradicted silhouette on the 14 Foot3D Multiview cases (42 views = the 3 requested views of each case), same triggers
(SAM score < 0.8, or more than 0.25 of the view's silhouette pixels contradicted by the other two views = B4 `mask_anomaly`) and same rules as `c5_resegment_low_score.py`.

This is the accuracy check of the C5 re-segmentation: C5 has no truth, so a smaller spread there could be a consistent shift to one side; on Foot3D the B4 length and width of every case can
be compared with the scan.  Read the docstring of `c5_resegment_low_score.py` for the prompts (six fixed configurations x three SAM candidates), the rules A, B, A_all, B_all and the
post-processing; they are identical here, with these differences:

* inputs are the files of `derived/c2_foot3d/b4_inputs` only (frames in `frames_three_views.zip`, FOCUS masks `masks_focus_rot3.zip`, current masks `masks_sam_leg.zip` and
  `masks_sam_leg_views.json`, cameras, `three_view_subsets.json`); no paper (the paper filter is not part of the Foot3D masks);
* only views whose current mask came from the FOCUS prompt (`prompt_source` = focus) are re-prompted; views with `cross-view` or no prompt (FOCUS mask below 2 % of the frame) are left as they
  are and listed in `summary.md`;
* the visual hull of rule B is carved in the Foot3D world (mm: x -250..350, y -200..200, z 0..250) from the other two requested views' current masks.

Evaluation (cloud thread, decided before the run): `b4_eval_foot3d.py --kinds sam --inputs <rule folder>` for the current masks and rule_A (B only reported), then for FL and FW the median
absolute error against the scan over the 14 cases (and the signed bias, SD, the worst case); the criterion of the decision thread is that the median absolute error of rule A does not rise by
more than 0.3 mm for either size.  Where a case has no low-score view its masks are the current ones, so only the cases with a changed mask can move.

    python scripts/run_with_memory_guard.py --log outputs/foot3d_reseg.guard.json -- python scripts/foot3d_resegment_low_score.py \\
        --b4-inputs <data>/derived/c2_foot3d/b4_inputs --output outputs/foot3d_reseg
    python scripts/foot3d_resegment_low_score.py --b4-inputs <data>/derived/c2_foot3d/b4_inputs --output <dir> --stub          # plumbing check without SAM

Output (the folder must not exist): rule_A/ rule_B/ rule_A_all/ rule_B_all/ (cameras.json, three_view_subsets.json, masks_sam_leg.zip, masks_sam_leg_views.json: an `--inputs` folder for
`b4_eval_foot3d.py`), pool.json, candidates.zip (candidates of the low-score views), summary.md, overlays_low_score.png.
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import b4_eval_foot3d as f3d  # noqa: E402
import c5_resegment_low_score as base  # noqa: E402
from c5_resegment_low_score import CONFIGS, KEEP, N_NEG, RULES, hull_region, iou, make_pool, outline, rule_a, rule_b, support_shares, trigger_label, triggers_of  # noqa: E402
from direct_measure.qc import UNSUPPORTED_MAX  # noqa: E402
from segment_sam_leg import CHECKPOINT, SCORE_FLAG, read_png_mask  # noqa: E402

HULL_BOUNDS = ((-250.0, 350.0), (-200.0, 200.0), (0.0, 250.0))      # mm, Foot3D world (z up, sole near z = 0)
FLOOR = 4.5                                                          # b4_eval_foot3d default (scan sole above the dataset z = 0)


def case_shares(cams_json, ids, masks):
    """Support shares of the requested views of one Foot3D case, in the working frame of b4_eval_foot3d (the views with a mask below 2 % of the image are left out of B4 and get None)."""
    use = [k for k, m in enumerate(masks) if float((m > 0).mean()) >= f3d.MIN_AREA]
    out = {i: None for i in ids}
    if len(use) < 2:
        return out
    cams, _ = f3d.canonical([f3d.camera_from_entry(cams_json[ids[k]]) for k in use], FLOOR)
    for k, u in zip(use, support_shares(cams, [masks[k] for k in use], f3d.BOX)):
        out[ids[k]] = u
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b4-inputs', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    ap.add_argument('--stub', action='store_true')
    a = ap.parse_args()
    if a.output.exists():
        ap.error('output must not exist')
    cameras = json.loads((a.b4_inputs / 'cameras.json').read_text())['cameras']
    subsets = json.loads((a.b4_inputs / 'three_view_subsets.json').read_text())
    views_json = json.loads((a.b4_inputs / 'masks_sam_leg_views.json').read_text())
    focus_zip = zipfile.ZipFile(a.b4_inputs / 'masks_focus_rot3.zip')
    sam_zip = zipfile.ZipFile(a.b4_inputs / 'masks_sam_leg.zip')
    frames = zipfile.ZipFile(a.b4_inputs / 'frames_three_views.zip')
    frame_names = {Path(n).stem if '/' not in n else n.rsplit('.', 1)[0]: n for n in frames.namelist()}
    predictor = base.StubPredictor() if a.stub else __import__('reconstruction.foot_seg.sam_wrapper', fromlist=['load_sam2']).load_sam2(a.checkpoint, device='cuda')
    a.output.mkdir(parents=True)
    cand_zip = zipfile.ZipFile(a.output / 'candidates.zip', 'w', zipfile.ZIP_DEFLATED)
    keys = [(case, v) for case in sorted(subsets) for v in subsets[case]['requested']]
    cur = {f'{c}/{v}': read_png_mask(sam_zip.read(f'{c}/{v}.png')) for c, v in keys}
    pool_json, choice, chosen, tiles = {}, {r: {} for r in RULES}, {}, []
    started = time.time()
    last = None
    share_before = {}
    for case in sorted(subsets):
        ids = subsets[case]['requested']
        for i, u in case_shares(cameras[case], ids, [cur[f'{case}/{v}'] for v in ids]).items():
            share_before[f'{case}/{i}'] = u
    for case, v in keys:
        key = f'{case}/{v}'
        old = views_json[key]
        focus = read_png_mask(focus_zip.read(f'{case}/{v}.png'))
        eligible = old['prompt_source'] == 'focus'
        low = 'sam_low_score' in old['flags']
        trig = triggers_of(low, share_before[key])
        if not eligible:
            pool_json[key] = dict(low_score=low, unsupported_share=share_before[key], triggers=trig, current_score=old['sam_score'], eligible=False, prompt_source=old['prompt_source'])
            for r_ in RULES:
                choice[r_][key] = None
            chosen[key] = {r_: None for r_ in RULES}
            continue
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(frames.read(frame_names[key]), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert rgb.shape[:2] == focus.shape, key
        pool = make_pool(predictor, rgb, focus, None, a.stub)
        others = [o for o in subsets[case]['requested'] if o != v]
        hull = hull_region([cameras[case][o] for o in others], [cur[f'{case}/{o}'] for o in others], cameras[case][v], (focus.shape[1], focus.shape[0]), bounds=HULL_BOUNDS)
        for c in pool:
            c['hull_iou'] = None if hull is None else iou(c['mask'], hull)
            c['area'] = float(c['mask'].mean())
        ia, ib = rule_a(pool), rule_b(pool)
        ok0 = [i for i in range(3) if pool[i]['kept'] >= KEEP]
        i0 = max(ok0, key=lambda i: pool[i]['score']) if ok0 else int(np.argmax([pool[i]['score'] for i in range(3)]))
        repro = dict(score_diff=abs(pool[i0]['score'] - old['sam_score']), mask_iou=iou(pool[i0]['mask'], cur[key]))
        choice['A'][key], choice['B'][key] = (ia, ib) if trig else (i0, i0)
        choice['A_all'][key], choice['B_all'][key] = ia, ib
        pool_json[key] = dict(low_score=low, unsupported_share=share_before[key], triggers=trig, current_score=old['sam_score'], eligible=True, prompt_source='focus', reproduces_current=repro, current_index=i0, hull=None if hull is None else float(hull.mean()),
                              choice=dict(A=ia, B=ib),
                              candidates=[{k: c[k] for k in ('config', 'margin', 'n_pos', 'k', 'score', 'kept', 'area', 'hull_iou')} | dict(admissible=i in base.admissible(pool)) for i, c in enumerate(pool)])
        chosen[key] = {r_: pool[choice[r_][key]] for r_ in RULES}
        if trig:
            for c in pool:
                ok, png = cv2.imencode('.png', c['mask'].astype(np.uint8) * 255)
                cand_zip.writestr(f'{key}/c{c["config"]}_k{c["k"]}.png', png.tobytes())
            tile = rgb[..., ::-1].copy()
            outline(tile, cur[key], (0, 0, 255), 2)
            outline(tile, pool[ia]['mask'], (0, 255, 0), 1)
            outline(tile, pool[ib]['mask'], (255, 0, 0), 1)
            cv2.putText(tile, f'{key} cur {old["sam_score"]:.2f} A {pool[ia]["score"]:.2f} B {pool[ib]["score"]:.2f}', (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            tiles.append(tile)
        if case != last:
            print(f'case {case}: {time.time() - started:.0f} s', flush=True)
            last = case
    cand_zip.close()
    for r_ in RULES:
        d = a.output / f'rule_{r_}'
        d.mkdir()
        for f in ('cameras.json', 'three_view_subsets.json'):
            shutil.copy(a.b4_inputs / f, d / f)
        z = zipfile.ZipFile(d / 'masks_sam_leg.zip', 'w', zipfile.ZIP_DEFLATED)
        vj = {}
        for case, v in keys:
            key = f'{case}/{v}'
            c = chosen[key][r_]
            mask = cur[key] if c is None else c['mask']
            ok, png = cv2.imencode('.png', mask.astype(np.uint8) * 255)
            z.writestr(f'{key}.png', png.tobytes())
            e = dict(views_json[key])
            if c is not None:
                changed = choice[r_][key] != pool_json[key]['current_index']
                flags = [f for f in e['flags'] if f != 'sam_low_score'] + (['sam_low_score'] if c['score'] < SCORE_FLAG else []) + (['sam_reprompted'] if changed else [])
                e.update(sam_score=c['score'], flags=flags, sam_area_fraction=float(mask.mean()),
                         reseg=dict(rule=r_, config=c['config'], mask_index=c['k'], original_score=views_json[key]['sam_score'], changed=bool(changed)))
            vj[key] = e
        z.close()
        (d / 'masks_sam_leg_views.json').write_text(json.dumps(vj, indent=1), encoding='utf-8')
    (a.output / 'pool.json').write_text(json.dumps(pool_json, indent=1), encoding='utf-8')
    # support shares (the B4 mask_anomaly quantity) of the masks of every rule folder
    share_after = {r_: {} for r_ in RULES}
    for r_ in RULES:
        for case in sorted(subsets):
            ids = subsets[case]['requested']
            masks = [cur[f'{case}/{v}'] if chosen[f'{case}/{v}'][r_] is None else chosen[f'{case}/{v}'][r_]['mask'] for v in ids]
            for i, u in case_shares(cameras[case], ids, masks).items():
                share_after[r_][f'{case}/{i}'] = u
    (a.output / 'support.json').write_text(json.dumps(dict(threshold=UNSUPPORTED_MAX, before=share_before, after=share_after), indent=1), encoding='utf-8')
    elig = {k: v for k, v in pool_json.items() if v['eligible']}
    trig_keys = [k for k, v in pool_json.items() if v['triggers']]
    kinds = {t: [k for k in trig_keys if trigger_label(pool_json[k]['triggers']) == t] for t in ('score', 'anomaly', 'score+anomaly')}
    anomalous = lambda sh, case: any(sh[f'{case}/{v}'] is not None and np.isfinite(sh[f'{case}/{v}']) and sh[f'{case}/{v}'] > UNSUPPORTED_MAX for v in subsets[case]['requested'])      # noqa: E731
    L = ['# Re-segmentation of the triggered SAM views (Foot3D Multiview, 14 cases x 3 requested views)', '',
         f'{len(pool_json)} views, {len(elig)} re-promptable (FOCUS prompt), {len(trig_keys)} triggered (score < 0.8 or support share > {UNSUPPORTED_MAX}): score only {len(kinds["score"])}, '
         f'anomaly only {len(kinds["anomaly"])}, both {len(kinds["score+anomaly"])}; of the triggered {sum(1 for k in trig_keys if pool_json[k]["eligible"])} re-promptable; '
         f'configurations {list(CONFIGS)}, {N_NEG} negative points.', '',
         'Reproduction of the current masks by configuration 0 (should be 0 / 1): largest score difference '
         f'{max(v["reproduces_current"]["score_diff"] for v in elig.values()):.3f}, smallest mask IoU {min(v["reproduces_current"]["mask_iou"] for v in elig.values()):.3f}.', '',
         '| view | trigger | current score | support share | A: config / score | B: config / score / hull IoU | rescued A | rescued B |', '|---|---|---|---|---|---|---|---|']
    fmt = lambda u: '-' if u is None else f'{u:.3f}'      # noqa: E731
    for k in trig_keys:
        p = pool_json[k]
        if not p['eligible']:
            L.append(f"| {k} | {trigger_label(p['triggers'])} | {p['current_score']:.3f} | {fmt(p['unsupported_share'])} | not re-prompted ({p['prompt_source']}) | | | |")
            continue
        ca, cb = p['candidates'][p['choice']['A']], p['candidates'][p['choice']['B']]
        L.append(f"| {k} | {trigger_label(p['triggers'])} | {p['current_score']:.3f} | {fmt(p['unsupported_share'])} | {ca['config']} / {ca['score']:.3f} | {cb['config']} / {cb['score']:.3f} / " +
                 (f"{cb['hull_iou']:.3f}" if cb['hull_iou'] is not None else '-') + f" | {'yes' if ca['score'] >= SCORE_FLAG else 'no'} | {'yes' if cb['score'] >= SCORE_FLAG else 'no'} |")
    nchg = {r_: sum(1 for k, v in elig.items() if choice[r_][k] != v['current_index']) for r_ in RULES}
    L += ['', 'Views whose mask changes under each rule: ' + ', '.join(f'{r_} {nchg[r_]}' for r_ in RULES) + '.',
          'Views not re-promptable (cross-view prompt or none): ' + ', '.join(k for k, v in pool_json.items() if not v['eligible']) + '.', '',
          f'Cases with a view above the support threshold ({UNSUPPORTED_MAX}) = B4 `mask_anomaly`: before {sum(anomalous(share_before, c) for c in subsets)} of {len(subsets)}; ' +
          ', '.join(f'{r_} {sum(anomalous(share_after[r_], c) for c in subsets)}' for r_ in RULES) + '.', '',
          '| case | support shares before | rule A | rule B |', '|---|---|---|---|']
    for case in sorted(subsets):
        ids = subsets[case]['requested']
        L.append(f'| {case} | ' + ' / '.join(fmt(share_before[f"{case}/{i}"]) for i in ids) + ' | ' + ' | '.join(' / '.join(fmt(share_after[r_][f"{case}/{i}"]) for i in ids) for r_ in ('A', 'B')) + ' |')
    L.append('')
    (a.output / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    if tiles:
        cols = 4
        th, tw = tiles[0].shape[:2]
        sheet = np.zeros((((len(tiles) + cols - 1) // cols) * th // 2, cols * tw // 2, 3), np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * th // 2:(r_ + 1) * th // 2, c_ * tw // 2:(c_ + 1) * tw // 2] = cv2.resize(t, (tw // 2, th // 2))
        cv2.imwrite(str(a.output / 'overlays_low_score.png'), sheet)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
