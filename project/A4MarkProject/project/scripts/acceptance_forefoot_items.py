"""Top-view forefoot items of the photo groups against the scan (analysis plan `reports/俯视前掌指标_分析方案.md`, section 3, with the revisions of section 8): D12 is judged; HVa, HVm, QVa,
the toe type, the forefoot outline, W80 and W90 are reported only (HVa, QVa and the outline marked `development set not passed`).  The same script scores P01 / P02 (validation) and, after the
freeze, P03-P06 (report only, acceptance analysis plan): it reads no photo results of other items and writes per-group numbers only into <out> (private, not for the code repository).

Two steps, so that the visual toe check is blind to the photo results:
    python scripts/acceptance_forefoot_items.py --stage toe-check --pairs <pairs.json> --out <dir> [--z0 <mm>]
        step 1, scan side only (no photo mask is read): <out>/toe_check_png/<group>.png and <out>/toe_check.json with the automatic toe rule per group and `visual_toes_merged: null`
    (a person fills `visual_toes_merged` true / false for every group from the PNGs alone)
    python scripts/acceptance_forefoot_items.py --stage score --toe-check <out>/toe_check.json --pairs <pairs.json> --out <dir> [--label <text>] [--z0 <mm>]
        step 2: refuses a judgement file that is not complete or belongs to another pairs.json or z0

pairs.json (paths relative to the file; every geometry in the B4 working frame of the group: mm, z = 0 on the paper, the frame of the B4 record's axis and pternion):
    {"groups": [{"group": "<id>", "subject": "P01", "side": "left|right",
                 "top_mask": "<png, the top-view mask of the v2 path (A2 refined, ends only), image frame>",
                 "top_camera": {"K": 3x3, "dist": [k1 k2 p1 p2 k3] | null, "R": 3x3, "t": [3], "width": w, "height": h} | "top_camera_file": "<json of that dict>",
                 "b4": "<B4 record json (`direct`: axis, pternion, FL)>" | "frame": {"pternion": [x, y], "axis": [dx, dy], "FL": mm},
                 "scan_mesh": "<obj of the same-station scan, registered to the group (A2 paper registration)>", "scan_units": "mm|m", "scan_transform": 4x4 | null,
                 "registration": {"rectangle_sd_mm": sd | null, "rectangle_vs_ink_mm": d | null, "ink_only": false, "flags": [...]}}]}
    registration.flags (required, may be empty): the `flags` of the registration of this scan as `scripts/s1_from_sheet.py` wrote them, copied verbatim -
                   <subject>_<side>_registration.json -> scans[<the row of this scan file>].registration.flags (`measurement.sheet_registration.register_scan`).  The script reads one of them,
                   `photo_length_implausible`: the paper length measured in the photos is more than 3 mm from A4 in one dimension (`completion_dims`), so that dimension of a missing scan side was
                   completed at the nominal A4 length; it is set by the sheet detection, before any size is measured or any result is seen (P01 right 1 and 2: about 2.5 mm along-axis registration error).

Per group three outlines go through `topview_forefoot.forefoot_items` in the same frame (the B4 axis, pternion and FL of the photo group, as deployed):
    photo   the top mask, rectified at z0 (`rectify`: camera rays cut the plane z = z0)
    main    the scan rendered with the top camera of the group, then the same code as the photo (analysis plan section 0: definition, perspective and projection plane cancel)
    ortho   the orthographic projection of the scan onto the floor (parallel reference: the perspective residual), with HVm also by the original definition (the true heel point)
Error = photo - main reference (the ortho reference beside it).

Left out of the D12 line, on the reference side only (never on a photo error), each listed:
    registration   the A2 rule = acceptance analysis plan section 5 item 4 (scan to the photo's camera frame): paper-rectangle registration SD > 1.5 mm, or paper rectangle and ink-print fit
                   more than 3 mm apart (`registration_status`)
    toes merged    the scan's own outline (ortho) without two toe tips of the toe-peak rule (a valley >= 1.5 mm between hallux and second toe), or the blind visual check of step 1 says merged
                   (both recorded, and a disagreement of the two); `toe_spacing_wide` (hallux tip to the next tip > 0.11 FL across: a merged hallux - second toe cleft makes the third toe the
                   'second', which the automatic rule cannot see) is a prompt for the visual check, not a rule
    reference      the main reference gives no D12 although the toes are apart (`reference_unavailable`)
More than 30 % of the paired groups left out: D12 is `undeterminable`.  Any other group without a photo D12 counts as not passed (failed groups are not dropped).

D12 line: |error| <= 2 mm in at least 80 % of the groups it is judged on; the pass rate with its Wilson 95 % interval.

Two columns (decision thread 2026-10-23): every summary is also given for the groups without `photo_length_implausible` (`summary.split`).  This is a split of the report only: no group is
left out by it, and the verdict is that of all groups.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from direct_measure.geometry import Camera  # noqa: E402
from measurement import topview_forefoot as T  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

Z0 = 15.0                       # mm, the projection plane of the analysis plan; section 8.2 (z0 = 10 mm) applies only if the Foot3D check holds - the freeze commit sets the value used
D12_LINE_MM = 2.0
D12_PASS_SHARE = 0.80
TOE_SPACING_HINT = 0.11         # x FL: hallux tip to the next tip wider than this -> `toe_spacing_wide`, a prompt for the visual check only (a merged hallux - second toe cleft makes the
                                # third toe the 'second'; the automatic rule cannot see that), not a rule
EXCLUDED_MAX_SHARE = 0.30       # more groups left out (registration, merged toes, reference) than this share of the paired groups: D12 cannot be judged
REG_SD_MAX_MM = 1.5             # acceptance analysis plan section 5 item 4: paper-rectangle registration SD
REG_DIFF_MAX_MM = 3.0           # same: paper rectangle against ink-print fit
SPLIT_FLAG = 'photo_length_implausible'     # registration flag of the sheet detection that splits the report into two columns (all / without it); never a reason to leave a group out
TOE_TYPE_MM = 2.0               # D12 > +2 Egyptian, < -2 Greek, else square (section 1)
ITEMS = ('D12', 'HVa', 'HVm', 'QVa', 'W80', 'W90')
NOT_PASSED_DEV = ('HVa', 'QVa', 'outline')          # development set not passed (decision thread 2026-10-23): reported, marked
KEEP = ITEMS + ('flags', 'outline', 'toe_peaks', 'HVm_heel')


def _load(base, v):
    if isinstance(v, str):
        with open(os.path.join(base, v), encoding='utf-8') as f:
            return json.load(f)
    return v


def camera_of(c):
    dist = np.zeros(5) if c.get('dist') is None else np.asarray(c['dist'], float)
    return Camera(np.asarray(c['K'], float), dist, np.asarray(c['R'], float), np.asarray(c['t'], float), (int(c['width']), int(c['height'])))


def frame_of(base, g):
    """(pternion, axis, FL) of the group: an explicit `frame`, or the B4 record (its `direct` block or the record itself)."""
    if 'frame' in g:
        f = g['frame']
        return np.asarray(f['pternion'], float)[:2], np.asarray(f['axis'], float)[:2], float(f['FL'])
    rec = _load(base, g['b4'])
    d = rec.get('direct', rec)
    fl = d['FL']
    fl = fl.get('raw_estimate', fl.get('estimate')) if isinstance(fl, dict) else fl
    return np.asarray(d['pternion'], float)[:2], np.asarray(d['axis'], float)[:2], float(fl)


def scan_of(base, g):
    V, F = load_obj(os.path.join(base, g['scan_mesh']))
    V = np.asarray(V, float) * (1000.0 if g.get('scan_units', 'mm') == 'm' else 1.0)
    if g.get('scan_transform') is not None:
        M = np.asarray(g['scan_transform'], float)
        V = V @ M[:3, :3].T + M[:3, 3]
    return V, np.asarray(F, int)


def render_mask(V, F, cam):
    """Silhouette of the mesh in the camera (z-buffer free: every triangle in front of the camera filled)."""
    uv, depth = cam.project(V)
    ok = (depth[F] > 1.0).all(1)
    tri = np.round(uv[F[ok]] * 16.0).astype(np.int32)
    m = np.zeros((cam.size[1], cam.size[0]), np.uint8)
    for t3 in tri:
        cv2.fillConvexPoly(m, t3, 255, lineType=cv2.LINE_8, shift=4)
    return m


def _slim(r):
    return {k: r.get(k) for k in KEEP}


def items_of_mask(mask, cam, frame, z0, medial_sign):
    """Items of a mask seen by `cam`, rectified at z0, in the frame; `mask_clipped` when the forefoot chains used touch the image border."""
    pt, ax, FL = frame
    uv = T.mask_outline(mask)
    if len(uv) < 10:
        return dict(flags=['no_mask'], outline=[])
    xy = T.rectify(uv, cam, z0)
    r = T.forefoot_items(xy, pt, ax, FL, medial_sign)
    q = uv[T.rectify_mask(uv, cam, z0)][T.used_points(xy, pt, ax, medial_sign, r)]
    w, h = cam.size
    if len(q) == 0 or q[:, 0].min() <= 1 or q[:, 1].min() <= 1 or q[:, 0].max() >= w - 2 or q[:, 1].max() >= h - 2:
        r['flags'].append('mask_clipped')
    return _slim(r)


def fin(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def toe_type(d12):
    if not fin(d12):
        return None
    return 'egyptian' if d12 > TOE_TYPE_MM else ('greek' if d12 < -TOE_TYPE_MM else 'square')


def registration_status(g):
    """The A2 registration rule of the acceptance analysis plan (section 5, item 4: scan to the photo's camera frame): the paper-rectangle registration with its SD > 1.5 mm, or the paper
    rectangle and the ink-print fit more than 3 mm apart, make the registration unreliable.  `registration` of the group: {"rectangle_sd_mm": sd | null, "rectangle_vs_ink_mm": d | null}
    (from `s1_from_sheet.py` / `sheet_registration`; null = that method gave nothing).  Returns (ok, reasons)."""
    r = g.get('registration')
    if r is None:
        raise ValueError(f"{g['group']}: no `registration` block (rectangle_sd_mm, rectangle_vs_ink_mm)")
    sd, diff = r.get('rectangle_sd_mm'), r.get('rectangle_vs_ink_mm')
    if sd is None and diff is None and r.get('ink_only') is not True:
        raise ValueError(f"{g['group']}: registration without a rectangle SD or an ink difference (say `ink_only: true` for an ink-print registration alone)")
    why = []
    if sd is not None and sd > REG_SD_MAX_MM:
        why.append('registration_sd_gt_1_5mm')
    if diff is not None and diff > REG_DIFF_MAX_MM:
        why.append('rectangle_vs_ink_gt_3mm')
    ok = not why
    if sd is None or diff is None:
        why.append('registration_single_method')                           # only one method gave a registration: noted, not a reason to leave the group out
    return ok, why


def split_flag(g):
    """True when the registration of the group carries `photo_length_implausible` (the `flags` of `registration`, copied from `s1_from_sheet.py`; the list is required, it may be empty)."""
    flags = (g.get('registration') or {}).get('flags')
    if not isinstance(flags, list):
        raise ValueError(f"{g['group']}: `registration.flags` missing (copy the registration flags of s1_from_sheet.py, an empty list when there are none)")
    return SPLIT_FLAG in flags


def scan_side(base, g, z0=Z0):
    """Everything of a group that comes from the reference side only - the scan, its registration, the top camera, the B4 frame - and never the photo mask: the main and ortho references and
    the reasons a group can be left out (step 1, and again in step 2)."""
    ms = 1 if g['side'] == 'right' else -1
    frame = frame_of(base, g)
    cam = camera_of(_load(base, g['top_camera']) if 'top_camera' in g else _load(base, g['top_camera_file']))
    V, F = scan_of(base, g)
    render = render_mask(V, F, cam)
    main = items_of_mask(render, cam, frame, z0, ms)
    pt, ax, FL = frame
    ortho = _slim(T.forefoot_items(T.ortho_outline(V, F), pt, ax, FL, ms, heel_outline=True))
    pk = ortho.get('toe_peaks') or []
    reg_ok, reg_why = registration_status(g)
    return dict(ms=ms, frame=frame, cam=cam, render=render, main=main, ortho=ortho, registration_ok=reg_ok, registration_flags=reg_why,
                scan_toes_merged_auto='toe_peaks_missing' in ortho.get('flags', []), toe_spacing_wide=bool(len(pk) >= 2 and abs(pk[0]['t'] - pk[1]['t']) > TOE_SPACING_HINT * FL))


def toe_check(base, pairs, z0, out):
    """Step 1 (blind): the scan-side toe image of every group and the judgement file to fill in, without reading any photo mask."""
    png = os.path.join(out, 'toe_check_png')
    os.makedirs(png, exist_ok=True)
    groups = {}
    for g in pairs['groups']:
        sc = scan_side(base, g, z0)
        name = f"{g['group'].replace('/', '__')}.png"
        cv2.imwrite(os.path.join(png, name), check_image(sc['main'], sc['ortho'], sc['frame'][2]))
        groups[g['group']] = dict(png=f'toe_check_png/{name}', scan_toes_merged_auto=sc['scan_toes_merged_auto'], toe_spacing_wide=sc['toe_spacing_wide'], visual_toes_merged=None)
    doc = dict(schema='forefoot_toe_check/1', pairs_sha256=pairs['_sha256'], z0=z0,
               instructions='Fill visual_toes_merged (true / false) for every group from its PNG alone: is there a cleft between the hallux and the second toe on the scan?  '
                            'Photo results are not available at this step and must not be looked up.', groups=groups)
    path = os.path.join(out, 'toe_check.json')
    json.dump(doc, open(path, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    return path


def score_group(base, g, z0=Z0, visual=None):
    """Step 2: one group scored; `visual` = the blind judgement of step 1 (True: the scan's hallux - second toe cleft is merged)."""
    sc = scan_side(base, g, z0)
    cam, frame, ms, main, ortho, render = sc['cam'], sc['frame'], sc['ms'], sc['main'], sc['ortho'], sc['render']
    mask = cv2.imread(os.path.join(base, g['top_mask']), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(g['top_mask'])
    photo = items_of_mask(mask, cam, frame, z0, ms)
    auto = sc['scan_toes_merged_auto']
    merged = bool(auto or visual)
    inter = int(((mask > 0) & (render > 0)).sum())
    union = int(((mask > 0) | (render > 0)).sum())
    out = dict(group=g['group'], subject=g.get('subject'), side=g['side'], z0=z0, registration_ok=sc['registration_ok'], registration_flags=sc['registration_flags'], **{SPLIT_FLAG: split_flag(g)},
               scan_toes_merged=merged, scan_toes_merged_auto=auto, scan_toes_merged_visual=visual, visual_disagrees=None if visual is None else bool(visual) != auto,
               toe_spacing_wide=sc['toe_spacing_wide'], reference_unavailable=not merged and not fin(main.get('D12')),
               silhouette_iou=inter / union if union else None, top_tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(cam.R[2][2]))))),
               photo=photo, main=main, ortho=ortho, errors={}, errors_ortho={})
    for it in ITEMS:
        x = photo.get(it)
        out['errors'][it] = x - main[it] if fin(x) and fin(main.get(it)) else None
        out['errors_ortho'][it] = x - ortho[it] if fin(x) and fin(ortho.get(it)) else None
    for ref, key in ((main, 'outline_rms_main'), (ortho, 'outline_rms_ortho')):
        ok = len(photo.get('outline') or []) >= 2 and len(ref.get('outline') or []) >= 2 and 'outline_leg_occluded' not in photo.get('flags', [])
        v = T.outline_distance(photo['outline'], ref['outline']) if ok else None
        out[key] = float(v) if v is not None and np.isfinite(v) else None
    out['toe_type'] = dict(photo=toe_type(photo.get('D12')), main=toe_type(main.get('D12')), ortho=toe_type(ortho.get('D12')))
    return out


def check_image(main, ortho, FL, px=4.0):
    """Scan side only (step 1): forefoot (s >= 0.55 FL) of the scan's orthographic outline (white) and of the scan rendered with the top camera (green), `px` pixels per mm; the toe tips of the
    orthographic outline as circles.  No photo outline is drawn."""
    s0, w = 0.55 * FL, 80.0
    H, W = int((FL * 1.08 - s0) * px) + 20, int(2 * w * px) + 20
    img = np.zeros((H, W, 3), np.uint8)

    def pts(P):
        P = np.asarray(P, float)
        return np.c_[10 + (P[:, 1] + w) * px, 10 + (FL * 1.08 - P[:, 0]) * px].round().astype(np.int32)

    for r, col in ((ortho, (255, 255, 255)), (main, (0, 200, 0))):
        if r.get('outline'):
            cv2.polylines(img, [pts(r['outline'])], False, col, 1, cv2.LINE_AA)
    for p in ortho.get('toe_peaks') or []:
        c = pts([[p['s'], p['t']]])[0]
        cv2.circle(img, (int(c[0]), int(c[1])), 6, (0, 255, 255), 1)
    cv2.putText(img, 'scan ortho (white), scan rendered with the top camera (green); toe tips found on the scan (circles)', (10, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return img


def _st(e):
    e = np.asarray([v for v in e if v is not None], float)
    if len(e) == 0:
        return dict(n=0)
    if len(e) == 1:
        return dict(n=1, bias=float(e[0]))
    return dict(n=int(len(e)), bias=float(e.mean()), sd=float(e.std(ddof=1)), rmse=float(np.sqrt(np.mean(e ** 2))), loa95=[float(e.mean() - 1.96 * e.std(ddof=1)), float(e.mean() + 1.96 * e.std(ddof=1))])


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(rows):
    """The summary of all groups (the verdict) and, under `split`, the same summary without the groups that carry `photo_length_implausible` (report only)."""
    s = _summary(rows)
    rest = [r for r in rows if not r.get(SPLIT_FLAG)]
    s['split'] = dict(flag=SPLIT_FLAG, flagged=[r['group'] for r in rows if r.get(SPLIT_FLAG)], without_flag=_summary(rest) if rest else None,
                      note='report only: no group is left out by the flag, the verdict is that of all groups')
    return s


def _summary(rows):
    reg = [r for r in rows if r['registration_ok']]
    judged = [r for r in reg if not r['scan_toes_merged'] and not r['reference_unavailable']]
    excluded = len(rows) - len(judged)
    passed = [r for r in judged if r['errors']['D12'] is not None and abs(r['errors']['D12']) <= D12_LINE_MM]
    no_value = [r['group'] for r in judged if r['errors']['D12'] is None]
    n = len(judged)
    lo, hi = wilson(len(passed), n)
    undeterminable = n == 0 or excluded > EXCLUDED_MAX_SHARE * len(rows)
    d12 = dict(n=n, paired=len(rows), excluded=excluded, passed=len(passed), share=len(passed) / n if n else None, line=f'|error| <= {D12_LINE_MM:g} mm in >= {D12_PASS_SHARE:.0%} of the groups',
               verdict='undeterminable' if undeterminable else ('passed' if len(passed) >= D12_PASS_SHARE * n else 'not passed'), wilson95=[lo, hi], no_photo_value=no_value,
               scan_toes_merged=[r['group'] for r in reg if r['scan_toes_merged']], reference_unavailable=[r['group'] for r in reg if r['reference_unavailable']], toe_spacing_wide=[r['group'] for r in reg if r.get('toe_spacing_wide')], visual_disagrees=[r['group'] for r in reg if r['visual_disagrees']],
               registration_failed={r['group']: r['registration_flags'] for r in rows if not r['registration_ok']}, main=_st([r['errors']['D12'] for r in judged]), ortho=_st([r['errors_ortho']['D12'] for r in judged]))
    rep = {}
    for it in ITEMS[1:]:
        rep[it] = dict(main=_st([r['errors'][it] for r in reg]), ortho=_st([r['errors_ortho'][it] for r in reg]), no_photo_value=sum(r['errors'][it] is None for r in reg),
                       development_set_not_passed=it in NOT_PASSED_DEV)
    rep['HVm_original_definition'] = dict(ortho=_st([r['photo']['HVm'] - r['ortho']['HVm_heel'] if fin(r['photo'].get('HVm')) and fin(r['ortho'].get('HVm_heel')) else None for r in reg]))
    rep['outline'] = dict(main=dict(n=sum(r['outline_rms_main'] is not None for r in reg), median_rms=_median([r['outline_rms_main'] for r in reg]), max_rms=_max([r['outline_rms_main'] for r in reg])),
                          ortho=dict(median_rms=_median([r['outline_rms_ortho'] for r in reg]), max_rms=_max([r['outline_rms_ortho'] for r in reg])), development_set_not_passed=True)
    tt = [r for r in judged if r['toe_type']['photo'] and r['toe_type']['main']]
    rep['toe_type_agreement'] = dict(n=len(tt), same=sum(r['toe_type']['photo'] == r['toe_type']['main'] for r in tt))
    feet = {}
    for r in reg:
        feet.setdefault((r['subject'], r['side']), []).append(r['photo'].get('D12'))
    rep['repeatability_D12_photo'] = {f'{s} {d}': dict(n=sum(fin(v) for v in vals), sd=_sd(vals)) for (s, d), vals in feet.items()}
    return dict(D12=d12, report_only=rep, groups=len(rows), z0=rows[0]['z0'] if rows else None)


def _median(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def _max(v):
    v = [x for x in v if x is not None]
    return float(max(v)) if v else None


def _sd(v):
    v = [x for x in v if fin(x)]
    return float(np.std(v, ddof=1)) if len(v) >= 2 else None


def _f(x, fmt='{:+.2f}'):
    return '-' if x is None else fmt.format(x)


def markdown(rows, s, label):
    d = s['D12']
    L = [f'# Top-view forefoot items{" — " + label if label else ""}', '',
         f"z0 = {s['z0']:g} mm.  Error = photo - scan rendered with the group's top camera (main reference); the orthographic scan beside it.  Only D12 is judged.  Private: per-group numbers below.", '',
         '## D12 (judged)', '', '| paired / left out / judged | passed | share | line | verdict | Wilson 95 % | bias / SD / RMSE (main) | bias / SD (ortho) |', '|---:|---:|---:|---|---|---|---|---|',
         f"| {d['paired']} / {d['excluded']} / {d['n']} | {d['passed']} | {_f(d['share'], '{:.0%}')} | {d['line']} | {d['verdict']} | "
         f"{_f(d['wilson95'][0], '{:.2f}')}-{_f(d['wilson95'][1], '{:.2f}')} | {_f(d['main'].get('bias'))} / {_f(d['main'].get('sd'), '{:.2f}')} / {_f(d['main'].get('rmse'), '{:.2f}')} | "
         f"{_f(d['ortho'].get('bias'))} / {_f(d['ortho'].get('sd'), '{:.2f}')} |", '',
         f"Left out: scan toes merged {d['scan_toes_merged'] or '-'}; main reference without D12 (scan rendered, toes not merged) {d['reference_unavailable'] or '-'}; registration failed (A2) {d['registration_failed'] or '-'}.  No photo D12 (counted as not passed): {d['no_photo_value'] or '-'}.  "
         f"Visual check disagrees with the automatic rule: {d['visual_disagrees'] or '-'}.  Toe spacing wide (visual check prompted): {d['toe_spacing_wide'] or '-'}.  "
         f"More than {EXCLUDED_MAX_SHARE:.0%} of the paired groups left out makes D12 undeterminable.", '',
         '## Report only', '', '| item | n | main: bias / SD / RMSE | ortho: bias / SD | no photo value | note |', '|---|---:|---|---|---:|---|']
    L = _split_section(s, L)
    for it in ITEMS[1:]:
        r = s['report_only'][it]
        L.append(f"| {it} | {r['main']['n']} | {_f(r['main'].get('bias'))} / {_f(r['main'].get('sd'), '{:.2f}')} / {_f(r['main'].get('rmse'), '{:.2f}')} | {_f(r['ortho'].get('bias'))} / {_f(r['ortho'].get('sd'), '{:.2f}')} | "
                 f"{r['no_photo_value']} | {'development set not passed' if r['development_set_not_passed'] else ''} |")
    o = s['report_only']['outline']
    L.append(f"| outline RMS distance | {o['main']['n']} | median {_f(o['main']['median_rms'], '{:.2f}')}, max {_f(o['main']['max_rms'], '{:.2f}')} | median {_f(o['ortho']['median_rms'], '{:.2f}')} | | development set not passed |")
    hv = s['report_only']['HVm_original_definition']['ortho']
    tt = s['report_only']['toe_type_agreement']
    L += ['', f"HVm against the original definition (true heel point, ortho scan): {_f(hv.get('bias'))} / {_f(hv.get('sd'), '{:.2f}')} (n {hv['n']}).  Toe type photo = main reference: {tt['same']} / {tt['n']}.",
          '', 'Photo D12 per foot (SD over its groups): ' + '; '.join(f"{k} {_f(v.get('sd'), '{:.2f}')} (n {v['n']})" for k, v in s['report_only']['repeatability_D12_photo'].items()), '',
          '## Per group (private)', '', '| group | tilt ° | IoU | D12 err | HVa err | QVa err | W80 err | W90 err | outline RMS | toe type photo / main | flags |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        e = r['errors']
        fl = sorted(set(r['photo'].get('flags', [])) | ({'scan_toes_merged'} if r['scan_toes_merged'] else set()) | ({SPLIT_FLAG} if r.get(SPLIT_FLAG) else set()) | set(r['registration_flags']))
        L.append(f"| {r['group']} | {r['top_tilt_deg']:.1f} | {_f(r['silhouette_iou'], '{:.3f}')} | {_f(e['D12'])} | {_f(e['HVa'])} | {_f(e['QVa'])} | {_f(e['W80'])} | {_f(e['W90'])} | "
                 f"{_f(r['outline_rms_main'], '{:.2f}')} | {r['toe_type']['photo']} / {r['toe_type']['main']} | {', '.join(fl)} |")
    return '\n'.join(L) + '\n'


def _split_section(s, L):
    """Insert, before the report-only table, the two columns all / without `photo_length_implausible` (report only)."""
    sp = s['split']
    w = sp['without_flag']
    head = L[:-4]
    cell = lambda x: '-' if x is None else (f"{x['D12']['passed']} / {x['D12']['n']} ({_f(x['D12']['share'], '{:.0%}')}), {_f(x['D12']['main'].get('bias'))} / {_f(x['D12']['main'].get('sd'), '{:.2f}')}")   # noqa: E731
    rep = lambda x, it: '-' if x is None else f"{_f(x['report_only'][it]['main'].get('bias'))} / {_f(x['report_only'][it]['main'].get('sd'), '{:.2f}')} (n {x['report_only'][it]['main']['n']})"   # noqa: E731
    sec = ['## Two columns: all groups / without `photo_length_implausible` (report only; the verdict is that of all groups)', '',
           f"Flagged groups: {', '.join(sp['flagged']) or '-'}.", '', '| quantity | all | without the flag |', '|---|---|---|',
           f"| D12 passed / judged (share), bias / SD | {cell(s)} | {cell(w)} |"]
    sec += [f"| {it} bias / SD (main) | {rep(s, it)} | {rep(w, it)} |" for it in ITEMS[1:]]
    ol = lambda x: '-' if x is None else _f(x['report_only']['outline']['main']['median_rms'], '{:.2f}')   # noqa: E731
    sec += [f"| outline RMS median | {ol(s)} | {ol(w)} |", '']
    return head + sec + L[-4:]


def main(argv=None):
    import hashlib
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage', choices=['toe-check', 'score'], required=True)
    ap.add_argument('--toe-check', help='step 2: the judgement file of step 1 with visual_toes_merged filled in for every group')
    ap.add_argument('--label', default='')
    ap.add_argument('--z0', type=float, default=Z0)
    a = ap.parse_args(argv)
    base = os.path.dirname(os.path.abspath(a.pairs))
    raw = open(a.pairs, 'rb').read()
    pairs = json.loads(raw.decode('utf-8'))
    pairs['_sha256'] = hashlib.sha256(raw).hexdigest()
    if any('visual_toes_merged' in g for g in pairs['groups']):
        ap.error('the visual judgement belongs in the toe-check file of step 1, not in pairs.json')
    os.makedirs(a.out, exist_ok=True)
    if a.stage == 'toe-check':
        print('step 1 written:', toe_check(base, pairs, a.z0, a.out), '- fill visual_toes_merged from the PNGs, then run --stage score --toe-check <that file>')
        return
    if not a.toe_check:
        ap.error('--stage score needs --toe-check (the filled judgement file of step 1)')
    tc = json.load(open(a.toe_check, encoding='utf-8'))
    if tc.get('pairs_sha256') != pairs['_sha256'] or tc.get('z0') != a.z0:
        ap.error('the toe-check file belongs to another pairs.json or z0')
    missing = [g['group'] for g in pairs['groups'] if not isinstance(tc['groups'].get(g['group'], {}).get('visual_toes_merged'), bool)]
    if missing:
        ap.error(f'visual_toes_merged not filled for {missing}')
    rows = [score_group(base, g, a.z0, tc['groups'][g['group']]['visual_toes_merged']) for g in pairs['groups']]
    s = summarize(rows)
    s['toe_check_file_sha256'] = hashlib.sha256(open(a.toe_check, 'rb').read()).hexdigest()
    json.dump(dict(summary=s, groups=rows), open(os.path.join(a.out, 'forefoot_items.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=float)
    md = markdown(rows, s, a.label)
    open(os.path.join(a.out, 'forefoot_items.md'), 'w', encoding='utf-8').write(md)
    d = s['D12']
    print(f"D12: {d['passed']} / {d['n']} within {D12_LINE_MM:g} mm ({d['excluded']} of {d['paired']} left out) -> {d['verdict']}; details in {a.out}")


if __name__ == '__main__':
    main()
