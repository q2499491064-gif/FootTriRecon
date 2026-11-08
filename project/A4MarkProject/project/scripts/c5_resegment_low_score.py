"""Re-segmentation of the SAM views with a low score (`sam_low_score`, score < 0.8) or a contradicted silhouette (B4 `mask_anomaly`) on the C5 groups (v1 chain: 12 groups; v2 chain: the 3
zoom-1.2068 groups, `derived/c5/v2/b4_inputs`), by rules that are fixed here, before any B4 length is computed from the new masks.

TRIGGER (pre-set, the same for C5 v1, C5 v2 and Foot3D; a view is re-segmented if either holds, the report names which)
  score    SAM score of the current mask < 0.8 (flag `sam_low_score`)
  anomaly  more than 0.25 of the silhouette pixels of the view are contradicted by the other two views (`direct_measure.qc.view_support` on the visual hull of the current masks, as B4 computes
           it for `mask_anomaly`; the view is one of `mask_anomaly_views` of the MVP export).  Computed here from `cameras.json` and the current masks; `support.json` holds the shares of all
           views before and, for every rule folder, after.

Why: on the 11 C5 groups with a B4 foot length, the number of views per capture with `sam_low_score` explains 77 % of the within-foot variance of FL (slope -2.3 mm per view, exact
permutation p 0.014, 4 feet; `project/reports/C5_B4足长拍摄间波动拆解.md`).  Is that the mask or the foot?  A mask that changes with the prompt but not with the foot answers it, and a rule
that picks the better mask without looking at the length is a deployable fix.

Prompts of the current masks (`segment_sam_leg.py c5`): box = FOCUS mask grown by 0.5 of its size, 3 positive points in the FOCUS mask, 4 negative points outside the box, 3 candidates
(multimask), the one that keeps >= 90 % of the FOCUS mask with the highest SAM score.  Here every view gets the same SAM call for six fixed prompt configurations

    CONFIGS = (box margin, positive points): (0.5, 3) = the current one, (0.25, 3), (0.75, 3), (0.5, 5), (0.25, 5), (0.75, 5)      4 negative points in all of them

-> 18 candidates per view.  Each candidate gets the same post-processing as the current masks (connected components touching the FOCUS mask, holes filled, paper-coloured regions removed).

RULES (applied to the triggered views only unless the name says _all; none of them uses a length, a truth or the other readings of the foot)
  A  highest SAM score among the candidates that keep >= 90 % of the FOCUS mask (ties: the earlier configuration).  The current choice is the best of the first configuration only, so
     A differs from it only where another prompt gives a strictly higher score.  PRIMARY RULE.
  B  highest agreement with the other two views: IoU of the candidate with the projection into this view of the visual hull of the other two views' current masks (4 mm voxels,
     masks dilated by 3 px), among the candidates that keep >= 90 % of the FOCUS mask (ties: the higher score).  Falls back to A where the hull has fewer than 50 voxels.
  A_all, B_all  the same rules applied to all views (control: do the views without a trigger move?).
A view is still `sam_low_score` after the rule if the chosen candidate scores < 0.8; `sam_reprompted` is added where the chosen candidate is not the current one.

The evaluation (done by the cloud thread on the output, B4 point estimates with `c5_b4_fl_views.py --inputs <rule folder>`):
  1  pooled within-foot SD of FL and FW over the groups with a B4 point estimate (11), with and without the three v1-chain groups; the same SD before; 95 % intervals
  2  whether the captures without a low-score view are still the longest of their foot
  3  deployable reading: number of low-score views rescued (chosen score >= 0.8), mean FL change per rescued and per not rescued view, FW change
  4  controls: A_all against A (views without a low score), the lateral view's pull before and after
  All rules are reported whatever they give.  Post-hoc rules on `candidates.zip` are exploratory and labelled so.

    python scripts/run_with_memory_guard.py --log outputs/c5_reseg.guard.json -- python scripts/c5_resegment_low_score.py \\
        --b4-inputs <data>/derived/c5/b4_inputs --runs outputs/c5/locked --output outputs/c5_reseg
    python scripts/run_with_memory_guard.py --log outputs/c5_v2_reseg.guard.json -- python scripts/c5_resegment_low_score.py \\
        --b4-inputs <data>/derived/c5/v2/b4_inputs --runs <folder of the v2 chain runs that segment_sam_leg.py used for the v2 b4_inputs> --output outputs/c5_v2_reseg
    python scripts/c5_resegment_low_score.py --b4-inputs <data>/derived/c5/b4_inputs --output <dir> --stub     # plumbing check without SAM or frames (grey frames, no paper filter)

Output (the folder must not exist):
    rule_A/, rule_B/, rule_A_all/, rule_B_all/   b4_inputs-style folders (cameras.json, groups.json, masks_sam_leg.zip, masks_sam_leg_views.json) for `b4_run_c5.py --inputs`
    pool.json         every candidate: view, configuration, mask index, score, share of the FOCUS mask kept, area, hull IoU, admissible, and the choice of each rule
    candidates.zip    PNG of the post-processed candidates of the triggered views (<group>/<view>/c<config>_k<index>.png)
    support.json      support shares of every view (the B4 mask_anomaly quantity): of the current masks and of the masks of each rule folder
    summary.md        counts by trigger (score / anomaly / both), per triggered view the choice of A and B, groups with a mask_anomaly before and after
    overlays_low_score.png   current (red), A (green), B (blue) outlines on the frame
One process, one frame at a time; about 6 SAM calls per view (36 views for the 12 v1 groups, 9 for the 3 v2 groups).
"""
import argparse
import contextlib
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
import b4_run_c5 as c5run  # noqa: E402
from direct_measure.hull import Silhouette, VisualHull  # noqa: E402
from direct_measure.qc import UNSUPPORTED_MAX, view_support  # noqa: E402
from segment_sam_leg import CHECKPOINT, SCORE_FLAG, clean, grown_box, outside_box_points, paper_polygon_mask, read_png_mask, remove_paper  # noqa: E402
from reconstruction.foot_seg.sam_wrapper import interior_points  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')
CONFIGS = ((0.5, 3), (0.25, 3), (0.75, 3), (0.5, 5), (0.25, 5), (0.75, 5))
N_NEG = 4
KEEP = 0.9
RULES = ('A', 'B', 'A_all', 'B_all')
HULL_X, HULL_Y, HULL_Z, HULL_STEP, HULL_DILATE = (-130.0, 130.0), (-175.0, 175.0), (0.0, 250.0), 4.0, 7
SIL_PAD = 60                                  # silhouette padding of the B4 visual hull (run_b4_direct.run)


class StubPredictor:
    """Plumbing check only: three nested masks of the prompt box region, scores that depend on the configuration."""

    def set_image(self, rgb):
        self.shape = rgb.shape[:2]

    def predict(self, point_coords, point_labels, box, multimask_output=True):
        h, w = self.shape
        x0, y0, x1, y1 = np.round(box[0]).astype(int)
        m = np.zeros((h, w), bool)
        m[y0:y1 + 1, x0:x1 + 1] = True
        masks = np.stack([cv2.erode(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0 for k in (41, 21, 5)])
        scores = np.array([0.55, 0.65, 0.7 + 0.02 * (len(point_coords) % 7)])
        return masks, scores, None


def project(cam, X):
    k, r, t = np.array(cam['K'], float), np.array(cam['R'], float), np.array(cam['t'], float)
    xc = X @ r.T + t
    z = xc[:, 2]
    uv = (xc[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]) @ k[:2, :2].T + k[:2, 2]
    return uv, z


def hull_region(cameras, masks, target, size_wh, bounds=None):
    """Projection into `target` of the visual hull of the other views' masks (None if the hull is empty).  `bounds`: ((x0, x1), (y0, y1), (z0, z1)) in mm of the world of the cameras (default: the C5 paper world)."""
    ax = [np.arange(lo, hi + 1e-6, HULL_STEP) for lo, hi in (bounds or (HULL_X, HULL_Y, HULL_Z))]
    X = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    keep = np.ones(len(X), bool)
    for cam, m in zip(cameras, masks):
        d = cv2.dilate(m.astype(np.uint8), np.ones((HULL_DILATE, HULL_DILATE), np.uint8)) > 0
        uv, z = project(cam, X)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (z > 0) & (u >= 0) & (u < d.shape[1]) & (v >= 0) & (v < d.shape[0])
        inside = np.zeros(len(X), bool)
        inside[ok] = d[v[ok], u[ok]]
        keep &= inside
    if keep.sum() < 50:
        return None
    uv, _ = project(target, X[keep])
    region = np.zeros((size_wh[1], size_wh[0]), np.uint8)
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (u >= 0) & (u < size_wh[0]) & (v >= 0) & (v < size_wh[1])
    region[v[ok], u[ok]] = 1
    region = cv2.morphologyEx(cv2.dilate(region, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return region > 0


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def support_shares(cams, masks, box):
    """What B4 computes for its `mask_anomaly` flag (direct_measure.qc.view_support on the visual hull of the masks): for every view, the share of the inner silhouette pixels
    whose ray has no point inside the silhouettes of the other views.  nan where no pixel looks into the working volume."""
    hull = VisualHull(cams, [Silhouette(m.astype(np.uint8) * 255, pad=SIL_PAD) for m in masks])
    return [float(x) for x in view_support(cams, hull, box)]


def triggers_of(low_score, share):
    """The two pre-set triggers of the re-segmentation (every data set alike): `score` = SAM score < 0.8 (flag sam_low_score of the current mask), `anomaly` = more than
    UNSUPPORTED_MAX (0.25) of the view's silhouette pixels are contradicted by the other two views (the view B4 names in `mask_anomaly_views`)."""
    return (['score'] if low_score else []) + (['anomaly'] if share is not None and np.isfinite(share) and share > UNSUPPORTED_MAX else [])


def trigger_label(t):
    return '+'.join(t) if t else '-'


@contextlib.contextmanager
def sam_context(stub):
    if stub:
        yield
    else:
        import torch
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            yield


def make_pool(predictor, rgb, focus, paper, stub):
    """All candidates of one view: dict(config, margin, n_pos, k, score, kept share of the FOCUS mask, post-processed mask)."""
    h, w = focus.shape
    pool = []
    with sam_context(stub):
        predictor.set_image(rgb)
        for ci, (margin, npos) in enumerate(CONFIGS):
            box = grown_box(focus, margin)
            pos = interior_points(focus, npos)
            neg = outside_box_points(box, (w, h), N_NEG)
            coords = np.concatenate([pos, neg]) if len(neg) else pos
            labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(int)
            masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, box=box[None], multimask_output=True)
            for k, (m, s) in enumerate(zip(masks.astype(bool), scores)):
                final = clean(m, focus)
                if not stub and paper is not None:
                    final, _ = remove_paper(final, focus, rgb, paper)
                pool.append(dict(config=ci, margin=margin, n_pos=npos, k=k, score=float(s), kept=float((m & focus).sum() / focus.sum()), mask=final))
    return pool


def admissible(pool):
    idx = [i for i, c in enumerate(pool) if c['kept'] >= KEEP]
    return idx or list(range(len(pool)))


def rule_a(pool):
    return max(admissible(pool), key=lambda i: (round(pool[i]['score'], 6), -i))


def rule_b(pool):
    if pool[0].get('hull_iou') is None:
        return rule_a(pool)
    return max(admissible(pool), key=lambda i: (round(pool[i]['hull_iou'], 6), round(pool[i]['score'], 6), -i))


def outline(image, mask, color, thickness=1):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, color, thickness)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b4-inputs', type=Path, required=True)
    ap.add_argument('--runs', type=Path, default=None, help='outputs/c5/locked: <group with __>/base/focus_runtime/prediction/<view>/rgb.png')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    ap.add_argument('--stub', action='store_true')
    a = ap.parse_args()
    if a.output.exists():
        ap.error('output must not exist')
    if not a.stub and a.runs is None:
        ap.error('--runs is required without --stub')
    groups = json.loads((a.b4_inputs / 'groups.json').read_text())
    cameras = json.loads((a.b4_inputs / 'cameras.json').read_text())['cameras']
    views_json = json.loads((a.b4_inputs / 'masks_sam_leg_views.json').read_text())
    focus_zip = zipfile.ZipFile(a.b4_inputs / 'masks_focus.zip')
    sam_zip = zipfile.ZipFile(a.b4_inputs / 'masks_sam_leg.zip')
    predictor = StubPredictor() if a.stub else __import__('reconstruction.foot_seg.sam_wrapper', fromlist=['load_sam2']).load_sam2(a.checkpoint, device='cuda')
    a.output.mkdir(parents=True)
    cand_zip = zipfile.ZipFile(a.output / 'candidates.zip', 'w', zipfile.ZIP_DEFLATED)
    cur = {f'{g}/{v}': read_png_mask(sam_zip.read(f'{g}/{v}.png')) for g in groups for v in VIEWS}
    foc = {f'{g}/{v}': read_png_mask(focus_zip.read(f'{g}/{v}.png')) for g in groups for v in VIEWS}
    pool_json, choice, chosen, tiles = {}, {r: {} for r in RULES}, {}, []
    started = time.time()
    share_before = {}
    for g in sorted(groups):
        cams = [c5run.camera_from_entry(cameras[g][v]) for v in VIEWS]
        for v, u in zip(VIEWS, support_shares(cams, [cur[f'{g}/{v}'] for v in VIEWS], c5run.BOX)):
            share_before[f'{g}/{v}'] = u
    for g in sorted(groups):
        for v in VIEWS:
            key = f'{g}/{v}'
            focus = foc[key]
            if a.stub:
                rgb = np.full(focus.shape + (3,), 128, np.uint8)
            else:
                rgb = cv2.cvtColor(cv2.imread(str(a.runs / g.replace('/', '__') / 'base/focus_runtime/prediction' / v / 'rgb.png')), cv2.COLOR_BGR2RGB)
                assert rgb.shape[:2] == focus.shape, key
            paper = paper_polygon_mask(cameras[g][v], (focus.shape[1], focus.shape[0]))
            pool = make_pool(predictor, rgb, focus, paper, a.stub)
            others = [o for o in VIEWS if o != v]
            hull = hull_region([cameras[g][o] for o in others], [cur[f'{g}/{o}'] for o in others], cameras[g][v], (focus.shape[1], focus.shape[0]))
            for c in pool:
                c['hull_iou'] = None if hull is None else iou(c['mask'], hull)
                c['area'] = float(c['mask'].mean())
            old = views_json[key]
            low = 'sam_low_score' in old['flags']
            trig = triggers_of(low, share_before[key])
            ia, ib = rule_a(pool), rule_b(pool)
            # the current choice reproduced from configuration 0 (the same selection as segment_sam_leg.segment_leg)
            ok0 = [i for i in range(3) if pool[i]['kept'] >= KEEP]
            i0 = max(ok0, key=lambda i: pool[i]['score']) if ok0 else int(np.argmax([pool[i]['score'] for i in range(3)]))
            repro = dict(score_diff=abs(pool[i0]['score'] - old['sam_score']), mask_iou=iou(pool[i0]['mask'], cur[key]))
            choice['A'][key] = ia if trig else i0
            choice['B'][key] = ib if trig else i0
            choice['A_all'][key] = ia
            choice['B_all'][key] = ib
            pool_json[key] = dict(low_score=low, unsupported_share=share_before[key], triggers=trig, current_score=old['sam_score'], reproduces_current=repro, current_index=i0, hull=None if hull is None else float(hull.mean()), choice=dict(A=ia, B=ib),
                                  candidates=[{k: c[k] for k in ('config', 'margin', 'n_pos', 'k', 'score', 'kept', 'area', 'hull_iou')} | dict(admissible=i in admissible(pool)) for i, c in enumerate(pool)])
            if trig:
                for i, c in enumerate(pool):
                    ok, png = cv2.imencode('.png', c['mask'].astype(np.uint8) * 255)
                    cand_zip.writestr(f'{key}/c{c["config"]}_k{c["k"]}.png', png.tobytes())
                tile = rgb[..., ::-1].copy()
                outline(tile, cur[key], (0, 0, 255), 2)
                outline(tile, pool[ia]['mask'], (0, 255, 0), 1)
                outline(tile, pool[ib]['mask'], (255, 0, 0), 1)
                cv2.putText(tile, f'{key} cur {old["sam_score"]:.2f} A {pool[ia]["score"]:.2f} B {pool[ib]["score"]:.2f}', (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(tile)
            chosen[key] = {r_: pool[choice[r_][key]] for r_ in RULES}
            pool_json[key]['chosen_mask_area'] = {r_: chosen[key][r_]['area'] for r_ in RULES}
        print(f'{g}: {time.time() - started:.0f} s', flush=True)
    cand_zip.close()
    for r_ in RULES:
        d = a.output / f'rule_{r_}'
        d.mkdir()
        for f in ('cameras.json', 'groups.json'):
            shutil.copy(a.b4_inputs / f, d / f)
        z = zipfile.ZipFile(d / 'masks_sam_leg.zip', 'w', zipfile.ZIP_DEFLATED)
        vj = {}
        for g in sorted(groups):
            for v in VIEWS:
                key = f'{g}/{v}'
                c = chosen[key][r_]
                mask = c['mask']
                ok, png = cv2.imencode('.png', mask.astype(np.uint8) * 255)
                z.writestr(f'{key.rsplit("/", 1)[0]}/{v}.png', png.tobytes())
                e = dict(views_json[key])
                changed = choice[r_][key] != pool_json[key]['current_index']
                flags = [f for f in e['flags'] if f != 'sam_low_score'] + (['sam_low_score'] if c['score'] < SCORE_FLAG else []) + (['sam_reprompted'] if changed else [])
                e.update(sam_score=c['score'], flags=flags, sam_area_fraction=float(mask.mean()), reseg=dict(rule=r_, config=c['config'], mask_index=c['k'], original_score=views_json[key]['sam_score'], changed=bool(changed)))
                vj[key] = e
        z.close()
        (d / 'masks_sam_leg_views.json').write_text(json.dumps(vj, indent=1), encoding='utf-8')
    (a.output / 'pool.json').write_text(json.dumps(pool_json, indent=1), encoding='utf-8')
    # support shares (the B4 mask_anomaly quantity) of the masks of every rule folder, same cameras and box as the shares that decided the triggers
    share_after = {r_: {} for r_ in RULES}
    for r_ in RULES:
        for g in sorted(groups):
            cams = [c5run.camera_from_entry(cameras[g][v]) for v in VIEWS]
            for v, u in zip(VIEWS, support_shares(cams, [chosen[f'{g}/{v}'][r_]['mask'] for v in VIEWS], c5run.BOX)):
                share_after[r_][f'{g}/{v}'] = u
    (a.output / 'support.json').write_text(json.dumps(dict(threshold=UNSUPPORTED_MAX, before=share_before, after=share_after), indent=1), encoding='utf-8')
    trig_keys = [k for k, v in pool_json.items() if v['triggers']]
    kinds = {t: [k for k in trig_keys if trigger_label(pool_json[k]['triggers']) == t] for t in ('score', 'anomaly', 'score+anomaly')}
    anomalous = lambda sh, g: any(np.isfinite(sh[f'{g}/{v}']) and sh[f'{g}/{v}'] > UNSUPPORTED_MAX for v in VIEWS)       # noqa: E731
    L = ['# Re-segmentation of the triggered SAM views (C5)', '', f'{len(pool_json)} views, {len(trig_keys)} triggered (score < 0.8 or support share > {UNSUPPORTED_MAX}): '
         f'score only {len(kinds["score"])}, anomaly only {len(kinds["anomaly"])}, both {len(kinds["score+anomaly"])}; configurations {list(CONFIGS)}, {N_NEG} negative points.', '',
         'Reproduction of the current masks by configuration 0 (should be 0 / 1): largest score difference '
         f'{max(v["reproduces_current"]["score_diff"] for v in pool_json.values()):.3f}, smallest mask IoU {min(v["reproduces_current"]["mask_iou"] for v in pool_json.values()):.3f}.', '',
         '| view | trigger | current score | support share | A: config / score | B: config / score / hull IoU | rescued A | rescued B |', '|---|---|---|---|---|---|---|---|']
    for k in trig_keys:
        p = pool_json[k]
        ca, cb = p['candidates'][p['choice']['A']], p['candidates'][p['choice']['B']]
        L.append(f"| {k} | {trigger_label(p['triggers'])} | {p['current_score']:.3f} | {p['unsupported_share']:.3f} | {ca['config']} / {ca['score']:.3f} | {cb['config']} / {cb['score']:.3f} / " +
                 (f"{cb['hull_iou']:.3f}" if cb['hull_iou'] is not None else '-') + f" | {'yes' if ca['score'] >= SCORE_FLAG else 'no'} | {'yes' if cb['score'] >= SCORE_FLAG else 'no'} |")
    nchg = {r_: sum(choice[r_][k] != pool_json[k]['current_index'] for k in pool_json) for r_ in RULES}
    L += ['', 'Views whose mask changes under each rule: ' + ', '.join(f'{r_} {nchg[r_]}' for r_ in RULES) + '.', '',
          f'Groups with a view above the support threshold ({UNSUPPORTED_MAX}) = B4 `mask_anomaly`: before {sum(anomalous(share_before, g) for g in groups)} of {len(groups)}; ' +
          ', '.join(f'{r_} {sum(anomalous(share_after[r_], g) for g in groups)}' for r_ in RULES) + '.', '',
          '| group | support shares before (top / medial / lateral) | ' + ' | '.join(f'rule {r_}' for r_ in ('A', 'B')) + ' |', '|---|---|---|---|']
    for g in sorted(groups):
        L.append(f'| {g} | ' + ' / '.join(f'{share_before[f"{g}/{v}"]:.3f}' for v in VIEWS) + ' | ' +
                 ' | '.join(' / '.join(f'{share_after[r_][f"{g}/{v}"]:.3f}' for v in VIEWS) for r_ in ('A', 'B')) + ' |')
    L.append('')
    (a.output / 'summary.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    if tiles:
        cols = 5
        th, tw = tiles[0].shape[:2]
        sheet = np.zeros((((len(tiles) + cols - 1) // cols) * th // 2, cols * tw // 2, 3), np.uint8)
        for i, t in enumerate(tiles):
            r_, c_ = divmod(i, cols)
            sheet[r_ * th // 2:(r_ + 1) * th // 2, c_ * tw // 2:(c_ + 1) * tw // 2] = cv2.resize(t, (tw // 2, th // 2))
        cv2.imwrite(str(a.output / 'overlays_low_score.png'), sheet)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
