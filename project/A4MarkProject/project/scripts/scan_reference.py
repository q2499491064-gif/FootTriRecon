"""Reference values of one foot from its hand-held scans (A7): scans -> S1 -> spec-v2.5 sizes -> mean and repeatability of 3 scans -> ink-footprint girth cross-check -> hand-table comparison.

    python scripts/scan_reference.py --subject P01 --side L --scans P01_L_scan1_raw.obj P01_L_scan2_raw.obj P01_L_scan3_raw.obj \
        --footprint P01_L_footprint.jpg --table 参考真值测量表_v6.xlsx --out <dir> [--tiers color holes cones] [--intrinsics intrinsics.json]

Writes <out>/<subject>_<side>_reference.json and .md.  The reference values stay in their own directory until the method is frozen (acceptance analysis plan, section 2): nothing here reads photo results.
Sealed subjects (SEALED_SUBJECTS: P03, the independent acceptance subject; or --sealed): the outputs go to <out>/sealed_phase2/ with a notice file, and the values are not printed - only the health of the run
(scans registered, flags) - because the reference values of that subject are opened once, after the method is frozen for the second phase (acceptance analysis plan, section 5).

    * registration mode (--mode): `s1` = the scan registered to the printed S1 sheet (colour / marker holes / cones; `scan_register`); `ring` = no S1 (relaxed rules of 2026-10-18, `measurement.scan_ring`): the ground
      plane is fitted in a ring 3-5 cm round the foot (--ring A B), the cleaned foot is the largest piece standing on the ground, the ink print is aligned to the low rim of the foot by a 2D rigid fit (the
      z_arch fallback when it does not fit), the sheet's outer frame is checked against A4 as a guard against unit errors; `auto` (default) = `s1` for an OBJ that carries colour (a material library or texture
      coordinates), `ring` for one that does not, and `ring` after a failed `s1`.
    * --health-only: prints (and writes <subject>_<side>_health.json) the health of the run without any size: scans that ran, the ring plane, the cleaning, the sheet check (the paper rectangle from four line fits with the plan's
      gate), the print alignment, the flags, and `reference_unstable` (range of FL or FW of the scans above 0.5 mm) with `reference_unstable_codes` (which of the two; codes only).
    * geometry screen (ring mode; acceptance analysis plan, section 3): the paper rectangle of a scan is held to the length of the paper measured in the photos (--paper-mm, or --paper-from the registration file
      of `s1_from_sheet.py`; the paper of the development photos, 211.6 x 297.6 mm, for a length the photos do not give, source `dev_default`): a side more than 3 mm off or a corner more than 1 degree off 90
      is `scan_geometry_distorted`, the scan does not enter the main reference (the mean of all scans is reported beside it); a scan whose paper rectangle has fewer than three sides cannot be checked
      (`scan_geometry_unchecked`) and does not pass.  One scan left: `single_scan_reference` (reference sigma = the larger of the SD of all scans and 0.5 mm); none left: `reference_geometry_suspect` (all scans).
    * footprint: `measurement.footprint_photo` (ink print on the liner paper, S1 frame); without a usable print the scan girths use the z_arch fallback (flag mesh_open_bottom, wider sigma_open).
    * registration tiers: colour, 6 mm marker holes, cones; the marker positions come from the footprint photo (`find_photo_markers`) unless --markers is given (S1 X Y, four pairs).
    * scale self-check: block spacing in the scan against the steel-ruler lines of page 7 of the table (design 150 / 237 mm when no table).
    * hand table (page 4): FL, FW, ... against the scan reference; IG, IG_GB: the tape is the reference (sigma = max(SD, 1 mm)), the scan value is the cross-check.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from measurement import footprint_photo as fph  # noqa: E402
from measurement import scan_reference as sref  # noqa: E402
from measurement.scan_io import obj_has_texture  # noqa: E402

CROSS_CODES = ('FL', 'FW', 'FWd', 'BG', 'IG', 'IG_GB', 'IH', 'AL', 'HW')
SEALED_SUBJECTS = ('P03', 'people3')                                # reference values opened only in the second phase of the acceptance (one shot, after the freeze)
SEALED_DIR = 'sealed_phase2'
CROSS_K = 2.0                                                      # |scan - tape| above CROSS_K sigma flags the cross-check
RING_FLAGS = ('scale_unit_suspect', 'footprint_alignment_failed', 'foot_choice_ambiguous', 'two_feet_merged', 'ring_plane_unavailable_first_plane_used')        # flags of the ring mode that go to the reference
MODES = ('auto', 's1', 'ring')


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not str(k).startswith('_')}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def load_intrinsics(path):
    if not path:
        return None
    d = json.loads(Path(path).read_text())
    return np.array(d['K'], float), np.array(d['dist'], float)


def load_paper_lengths(path):
    """The paper lengths measured in the photos (`photo_sheet.lengths_mm` u, v of the registration file of `s1_from_sheet.py`; None where the photos did not measure it) or None without a file."""
    if not path:
        return None
    ps = json.loads(Path(path).read_text()).get('photo_sheet') or {}
    return [x for x in (ps.get('lengths_mm') or {}).values() if x is not None] or None


def footprint_and_markers(photo, spec, intrinsics=None, tiers=('color', 'holes', 'cones'), markers=None):
    """(footprint or None, marker dict for register_scan or None, info)."""
    import cv2
    info = dict(photo=Path(photo).name if photo else None, ok=False, flags=[])
    if not photo:
        info['reason'] = 'no footprint photo given'
        return None, markers, info
    img = cv2.imread(str(photo))
    if img is None:
        info['reason'] = 'footprint photo cannot be read'
        return None, markers, info
    r = fph.footprint_from_photo(img, spec, intrinsics=intrinsics)
    info.update(ok=bool(r['ok']), flags=list(r['flags']), reason=r.get('reason'), stats=r.get('stats'), rectify=r.get('rectify'))
    mk = markers
    if mk is None and any(t in tiers for t in ('holes', 'cones')) and r.get('rect') is not None:
        mk = {}
        for tier, kind in (('holes', 'dot'), ('cones', 'cone')):
            f = fph.find_photo_markers(r['rect'], kind=kind)
            info.setdefault('markers_found', {})[tier] = int(len(f['centres']))
            if len(f['centres']) == 4:
                mk[tier] = f['centres']
    return (r['footprint'] if r['ok'] else None), mk, info


def hand_cross_check(hand, reference, results):
    """Hand table entries of the foot against the scan reference.  hand: {code: rec} of `read_hand_table`.  Rows: code, hand mean, scan mean, scan - hand, sigma used, flag."""
    rows = []
    for code in CROSS_CODES:
        h = hand.get(code)
        if h is None or code not in reference['mean']:
            continue
        sd_scan = reference['sd'].get(code, 0.0)
        vals = [r['open_bottom'].get('sigma', {}).get(code) for r in results if r.get('ok') and r.get('open_bottom')]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        sig_ink = float(np.mean(vals)) if vals else 0.0
        sig_ref = h.get('sigma_ref', h['sd'] if np.isfinite(h['sd']) else 0.0)
        sig = float(np.sqrt(sig_ref ** 2 + sig_ink ** 2 + sd_scan ** 2))
        d = reference['mean'][code] - h['mean']
        rows.append(dict(code=code, hand_mean=h['mean'], hand_n=h['n'], hand_retake=h['retake'], scan_mean=reference['mean'][code], scan_sd=sd_scan, diff=d, sigma=sig,
                         tape_reference=code in sref.TAPE_ITEMS, flag=bool(code in sref.TAPE_ITEMS and abs(d) > CROSS_K * max(sig, 1e-9))))
    return rows


def pick_mode(path, mode):
    """`auto`: S1 registration for an OBJ with colour, the ring mode for one without (a blue-light export without colour cannot be registered to the printed sheet)."""
    if mode != 'auto':
        return mode
    return 's1' if obj_has_texture(path) else 'ring'


def run_foot(subject, side, scans, footprint_photo=None, table=None, tiers=('color', 'holes', 'cones'), intrinsics=None, markers=None, ppm=6.0, spec=None, mode='auto', ring=None, photo_paper_mm=None):
    """All of one foot: returns the result dict (json-ready after `jsonable`).  `photo_paper_mm`: the paper lengths measured in the photos (one or two numbers) for the geometry screen of the ring-mode scans."""
    if spec is None:
        from reconstruction.marked_a4_v2.board import load_board_spec
        spec = load_board_spec()
    spacing, sheet = (150.0, 237.0), None
    hand = None
    if table:
        sheet = sref.read_caliper_sheet(table)
        spacing = sref.spacing_from_sheet(sheet)
        hand = sref.read_hand_table(table).get((str(subject), str(side)), {})
    fp, mk, finfo = footprint_and_markers(footprint_photo, spec, intrinsics, tiers if mode != 'ring' else (), markers)
    paper_mm, paper_src = sref.paper_reference(photo_paper_mm)
    results = []
    for p in scans:
        m = pick_mode(p, mode)
        r = sref.process_scan(p, side, spec=spec, tiers=tiers, marker_xy_s1=mk, footprint=fp, ppm=ppm, mode=m, ring=ring)
        if mode == 'auto' and m == 's1' and not r['ok']:
            why = r.get('reason')
            r = sref.process_scan(p, side, spec=spec, footprint=fp, mode='ring', ring=ring)                  # a coloured scan that cannot be registered to S1 is still a scan
            r['s1_attempt_failed'] = why
        r.pop('mesh', None)
        r['file'] = Path(p).name
        if r['ok']:
            if r.get('mode') == 'ring':
                g = sref.geometry_screen(r.get('paper_check'), paper_mm, paper_src)
                r['geometry_screen'] = g
                r['flags'] = sorted(set(r.get('flags') or []) | ({'scan_geometry_distorted'} if g['distorted'] else {'scan_geometry_unchecked'} if not g['checked'] else set()))
            else:
                r['geometry_screen'] = dict(applies=False)                                                    # registered to the printed sheet: its own scale check
        if r['ok'] and (r.get('registration') or {}).get('tier') == 'color':
            r['scale_check'] = sref.scale_check(r['registration'], spacing)
        results.append(r)
    ref = sref.reference_from_scans(results)
    sc = [r['scale_check'] for r in results if r.get('scale_check', {}).get('ok')]
    if any(s['flag'] for s in sc):
        ref['flags'].append('scale_check_deviation_above_0.3mm')
    if fp is None:
        ref['flags'].append('no_footprint_ig_igGB_from_fallback')
    if any('footprint_outside_foot' in (r.get('flags') or []) for r in results):
        ref['flags'].append('footprint_outside_foot')
    for fl in RING_FLAGS:
        if any(fl in (r.get('flags') or []) for r in results):
            ref['flags'].append(fl)
    if len({r.get('mode') for r in results if r.get('ok')}) > 1:
        ref['flags'].append('mixed_registration_modes')
    if any('ink_wall_suspect' in (r.get('flags') or []) for r in results):
        ref['flags'].append('ink_wall_suspect')                  # a wall under the arch: IG, IG_GB of those scans are withheld (BG is not affected), no scan cross-check of them
    out = dict(subject=subject, side=side, n_scans=len(results), mode=mode, tiers=list(tiers), spacing_mm=list(spacing), footprint=finfo, reference=ref, scans=results)
    if hand is not None:
        out['hand'] = hand
        out['cross_check'] = hand_cross_check(hand, ref, results)
        if any(r['flag'] for r in out['cross_check']):
            ref['flags'].append('tape_scan_disagree')
    return out


def scan_health(r):
    """The health of one scan result, without any size: did it run, in which mode, why not, the flags, and the numbers that say how well each step went."""
    def pick(d, keys):
        return {k: d.get(k) for k in keys if k in d} if isinstance(d, dict) else None
    h = dict(file=r.get('file'), ok=bool(r.get('ok')), mode=r.get('mode'), reason=r.get('reason'), flags=sorted(set(r.get('flags') or [])), s1_attempt_failed=r.get('s1_attempt_failed'),
             registration_tier=(r.get('registration') or {}).get('tier'), scene_extent_mm=r.get('scene_extent_mm'), floor_offset_mm=r.get('floor_offset'))
    h['ground'] = pick(r.get('ground'), ('ring', 'ring_faces', 'ring_rms_mm', 'tilt_deg', 'offset_at_foot_mm', 'other_tall', 'flags'))
    h['clean'] = pick(r.get('clean'), ('ok', 'ground_band_mm', 'second_piece_ratio', 'floor_remnant_faces', 'flags', 'reason'))                       # no extent of the foot: nothing here may stand in for a size
    h['sheet_check'] = pick(r.get('paper_check'), ('ok', 'reason', 'unit_suspect', 'covers_a4', 'outer_rect_mm', 'rect_mm', 'dev_mm', 'sides_mm', 'corner_deg', 'n_edges', 'edges', 'residual_mm', 'yaw_deg', 'gate'))              # the paper rectangle of four line fits and the plan's gate; the outer frame only guards the unit
    h['geometry_screen'] = pick(r.get('geometry_screen'), ('applies', 'checked', 'passed', 'distorted', 'reasons', 'max_side_dev_mm', 'max_corner_dev_deg'))
    h['print_alignment'] = pick(r.get('footprint_alignment'), ('accepted', 'reason', 'rms_mm', 'c_mm', 'flip_rms_mm', 'orientation', 'end_width_ratio', 'rim_points', 'rim_span', 'conditioning'))
    h['print_inside_foot'] = pick(r.get('footprint_check'), ('outside_p99_mm', 'flag'))
    h['open_bottom'] = pick(r.get('open_bottom'), ('mesh_open_bottom', 'footprint_source', 'rule'))
    return h


def foot_health(res):
    """Health of a whole foot (`run_foot` result) without sizes: scans that ran, the reference flags, `reference_unstable` (range of FL or FW above 0.5 mm) and which of the two (`reference_unstable_codes`, codes only), the health of every scan."""
    ref = res['reference']
    g = [r['geometry_screen'] for r in res['scans'] if r.get('geometry_screen', {}).get('applies')]
    return dict(subject=res['subject'], side=res['side'], mode=res.get('mode'), n_scans=res['n_scans'], n_ok=ref['n'], n_main=ref.get('n_main'), reference_unstable='reference_unstable' in ref['flags'], reference_unstable_codes=list(ref.get('unstable_codes', [])),
                reference_unstable_codes_all_scans=list(ref.get('all_scans', {}).get('unstable_codes', [])), single_scan_reference='single_scan_reference' in ref['flags'], reference_geometry_suspect='reference_geometry_suspect' in ref['flags'],
                main_set=ref.get('main_set'), screened_out=list(ref.get('screened_out', [])), paper_reference_mm=(g[0]['paper_reference_mm'] if g else None), paper_reference_source=(g[0]['paper_reference_source'] if g else None),
                reference_flags=list(ref['flags']), footprint=dict(ok=res['footprint']['ok'], reason=res['footprint'].get('reason'), flags=res['footprint'].get('flags')), scans=[scan_health(r) for r in res['scans']])


def markdown(res):
    ref = res['reference']
    L = [f"# 扫描参考值 {res['subject']} {res['side']}", '', f"- 扫描 {ref['n']}/{res['n_scans']} 次可用；配准档位：" + '、'.join(sorted({(r.get('registration') or {}).get('tier', '失败') for r in res['scans']})),
         f"- 注册方式：" + '、'.join(sorted({str(r.get('mode')) for r in res['scans']})),
         f"- 足迹照：{'可用' if res['footprint']['ok'] else '不可用（' + str(res['footprint'].get('reason')) + '）'}；参考值标志：{', '.join(ref['flags']) or '无'}"]
    if ref.get('n_screened_out') or ref.get('main_set') == 'all':
        L.append(f"- 几何筛选：主参考值用 {ref['n_main']}/{ref['n']} 次（{'全部各次，没有一次通过' if ref['main_set'] == 'all' else '被筛掉：' + '、'.join(map(str, ref['screened_out']))}）；全部各次的平均并列在表中")
    allm = ref.get('all_scans', {})
    show_all = bool(ref.get('n_screened_out') or ref.get('main_set') == 'all')
    show_sig = bool(ref.get('sigma_ref'))
    L += ['', '| 尺寸 | 平均 (mm) | SD | 极差 | n |' + (' 全部各次平均 | 全部各次 SD |' if show_all else '') + (' 参考 σ（单次） |' if show_sig else ''), '|---|---:|---:|---:|---:|' + ('---:|---:|' if show_all else '') + ('---:|' if show_sig else '')]
    for k in sref.SIZE_KEYS:
        if k in ref['mean']:
            L.append(f"| {k} | {ref['mean'][k]:.2f} | {ref['sd'].get(k, float('nan')):.2f} | {ref['range'].get(k, float('nan')):.2f} | {ref['n_per_size'][k]} |"
                     + (f" {allm['mean'].get(k, float('nan')):.2f} | {allm['sd'].get(k, float('nan')):.2f} |" if show_all else '') + (f" {ref['sigma_ref'][k]:.2f} |" if show_sig else ''))
    sc = [(r['file'], r['scale_check']) for r in res['scans'] if r.get('scale_check', {}).get('ok')]
    if sc:
        L += ['', '尺度自检（块间距离，扫描 − 钢尺）：'] + [f"- {f}：水平 {c['dev_mm'][0]:+.2f}，竖直 {c['dev_mm'][1]:+.2f} mm{'（超 0.3，标红）' if c['flag'] else ''}" for f, c in sc]
    if res.get('cross_check'):
        L += ['', '手测对照（扫描 − 手测；IG、IG_GB 以卷尺为参考，扫描值只作交叉核对）：', '', '| 项 | 手测 | 扫描 | 差 | σ | 标志 |', '|---|---:|---:|---:|---:|---|']
        for r in res['cross_check']:
            L.append(f"| {r['code']} | {r['hand_mean']:.2f} | {r['scan_mean']:.2f} | {r['diff']:+.2f} | {r['sigma']:.2f} | {'不一致' if r['flag'] else ''}{' 手测需重测' if r['hand_retake'] else ''} |")
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--subject', required=True)
    ap.add_argument('--side', required=True, choices=['L', 'R'])
    ap.add_argument('--scans', nargs='+', required=True)
    ap.add_argument('--footprint')
    ap.add_argument('--table')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tiers', nargs='+', default=['color', 'holes', 'cones'])
    ap.add_argument('--intrinsics', help='json with K and dist of the phone camera of the footprint photo (B2)')
    ap.add_argument('--markers', nargs=8, type=float, metavar=('X1', 'Y1', 'X2', 'Y2', 'X3', 'Y3', 'X4', 'Y4'), help='marker positions in S1 (X right, Y up the page), instead of the footprint photo')
    ap.add_argument('--ppm', type=float, default=6.0)
    ap.add_argument('--mode', choices=MODES, default='auto', help='s1: register to the printed sheet (colour / markers); ring: no sheet, ground fitted in a ring round the foot, print aligned to the foot; auto: s1 for an OBJ with colour, else ring')
    ap.add_argument('--ring', nargs=2, type=float, metavar=('NEAR', 'FAR'), help='ring mode: distance range (mm) from the foot of the ground faces the ground plane is fitted to (default 30 50)')
    ap.add_argument('--paper-mm', nargs='+', type=float, metavar='MM', help='geometry screen: the paper lengths measured in the photos (a short and/or a long one); without them the paper of the development photos (211.6 x 297.6 mm) is used')
    ap.add_argument('--paper-from', help='geometry screen: the <subject>_<side>_registration.json of s1_from_sheet.py (photo_sheet.lengths_mm); --paper-mm wins')
    ap.add_argument('--health-only', action='store_true', help='print and write the health of the run (<subject>_<side>_health.json) instead of the reference values: no size is printed or written')
    ap.add_argument('--sealed', action='store_true', help='write to <out>/sealed_phase2 and print no values (automatic for SEALED_SUBJECTS)')
    a = ap.parse_args(argv)
    sealed = a.sealed or a.subject.lower() in [x.lower() for x in SEALED_SUBJECTS]
    mk = np.array(a.markers).reshape(4, 2) if a.markers else None
    res = run_foot(a.subject, a.side, a.scans, a.footprint, a.table, tuple(a.tiers), load_intrinsics(a.intrinsics), mk, a.ppm, mode=a.mode, ring=a.ring, photo_paper_mm=a.paper_mm or load_paper_lengths(a.paper_from))
    out = Path(a.out) / SEALED_DIR if sealed else Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    health = jsonable(foot_health(res))
    if a.health_only:
        (out / f'{a.subject}_{a.side}_health.json').write_text(json.dumps(health, indent=1, ensure_ascii=False))
        print(json.dumps(health, indent=1, ensure_ascii=False))
        return res
    stem = f'{a.subject}_{a.side}_reference'
    (out / f'{stem}.json').write_text(json.dumps(jsonable(res), indent=1, ensure_ascii=False))
    (out / f'{stem}.md').write_text(markdown(res))
    (out / f'{a.subject}_{a.side}_health.json').write_text(json.dumps(health, indent=1, ensure_ascii=False))
    if sealed:
        (out / '第二阶段前不开.md').write_text(f'# 第二阶段前不开\n\n{a.subject} 是独立验收受试者：这个目录里的参考值只在方法为第二阶段冻结、记下哈希之后一次性打开（验收分析预案第 5 节）。'
                                           '在此之前不和任何照片结果对比，不进调参和阈值选择。\n')
        ok = [r for r in res['scans'] if r.get('ok')]
        print(f'[sealed] {a.subject} {a.side}: {len(ok)} / {len(res["scans"])} scans registered; reference flags: {res["reference"]["flags"]}; outputs in {out} (values not printed)')
        print(json.dumps(health, indent=1, ensure_ascii=False))                  # health only: no size is in it
    else:
        print(markdown(res))
    return res


if __name__ == '__main__':
    main()
