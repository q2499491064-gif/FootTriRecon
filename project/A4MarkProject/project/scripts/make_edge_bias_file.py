"""The edge-bias file of the B4 runs with the scalar bias taken off (v2 item 1, the pre-set exception of the acceptance analysis): b and the measured sigma_edge with the registration that allowed them.
Nothing here measures b: the number comes from the contour comparison against a co-registered scan (`direct_measure.edge_bias.edge_sigma`, selection thread) and is an input.

    python scripts/make_edge_bias_file.py (--b-json <result of edge_bias.edge_sigma: b_mm, sigma_edge_mm> | --b-mm B --sigma-edge-mm S) \\
        (--registration-sd-mm SD --foot-decision foot_b_decision.json | --registration dataset) [--source "text"] --out edge_bias.json

`--b-end-mm` (v2 candidate "ends only", decision thread 2026-10-19) adds the bias at the heel and toe alone to the same file, under the same gate; `--edge-bias-mode ends` of the runners then moves only the two
ends of the foot by it (classes of the first B4 measurement, `direct_measure.edge_bias.end_offset_field`) and leaves the sides and the instep; the scalar b stays in the file as the other reading.

Then `b4_run_c5.py --edge-bias edge_bias.json ...`, `b4_eval_foot3d.py --edge-bias edge_bias.json ...`, `run_b4_direct.py --edge-bias ...`: per view the offset in pixels is b times the pixels per mm of the camera at the foot;
the signed distance map of every silhouette is shifted inward by it (b > 0: the SAM mask is bigger than the scan silhouette; b < 0 dilates), so the visual hull and every query of the
measurement see an edge moved by a fraction of a pixel, and the contour points move inward along the outward normals by the same amount (a binary mask could only move by whole pixels: at about 2 px/mm an
offset of 0.4 px would do nothing and 0.6 px would erode one pixel, an error as large as b); the mask-threshold draw of the Monte Carlo is N(0, sigma_edge) per view instead of U(-1, 1) px.  The runners accept
the file for the plain SAM masks only (`--masks sam` of b4_run_c5.py, `--kinds sam` of b4_eval_foot3d.py).

Gate (acceptance analysis plan, main a5021cc): b exists only where the registration SD of the scan is at most 1.5 mm (`sheet_registration.B_SD_MAX_MM`); a larger SD, or a sheet registration without an SD, is refused
here and again when a runner reads the file.  A sheet registration also needs the verdict of its whole foot (`--foot-decision`, `scripts/b_foot_decision.py`, v2): where any photo group failed the plausibility check, or no group
passed it against the B4 hull, the foot has no b and no file is written.  Foot3D is co-registered by the dataset (`--registration dataset`): its b is the calibration of the method itself and not evidence for P01 / P02 / P03.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from direct_measure import edge_bias as eb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b-json')
    ap.add_argument('--b-mm', type=float)
    ap.add_argument('--sigma-edge-mm', type=float)
    ap.add_argument('--b-end-mm', type=float, default=None, help="v2 candidate 'ends only': the bias at the two ends of the foot (heel and toe) alone, same sign as b (< 0: the mask is shorter than the scan there); read with --edge-bias-mode ends")
    ap.add_argument('--b-end-source', default=None, help='free text: how b_end was measured (batches, pixel counts)')
    ap.add_argument('--registration-sd-mm', type=float, help='registration SD of the scan that b was measured against (sheet_registration.registration_sd, mm)')
    ap.add_argument('--registration', choices=['sheet', 'dataset'], default=None, help="default 'sheet' with --registration-sd-mm; 'dataset': the scan is co-registered by the dataset (Foot3D)")
    ap.add_argument('--foot-decision', default=None, help='foot_b_decision/1 file of scripts/b_foot_decision.py: the plausibility verdict of the foot over all its photo groups (needed with a sheet registration)')
    ap.add_argument('--source', default=None, help='free text: where b was measured (dataset, commit, date)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    source = dict(text=a.source) if a.source else {}
    if a.b_json:
        d = json.load(open(a.b_json, encoding='utf-8'))
        for key in ('b_mm', 'sigma_edge_mm'):
            if key not in d:
                raise SystemExit(f'{a.b_json} has no {key}')
        b_mm, sigma = float(d['b_mm']), float(d['sigma_edge_mm'])
        source['b_json'] = os.path.basename(a.b_json)
        if a.b_end_mm is None and d.get('b_end_mm') is not None:
            a.b_end_mm = float(d['b_end_mm'])
    elif a.b_mm is not None and a.sigma_edge_mm is not None:
        b_mm, sigma = a.b_mm, a.sigma_edge_mm
    else:
        raise SystemExit('give --b-json or both --b-mm and --sigma-edge-mm')
    if a.b_end_source:
        source['b_end'] = a.b_end_source
    registration = a.registration or ('sheet' if a.registration_sd_mm is not None else None)
    if registration is None:
        raise SystemExit("give --registration-sd-mm (the gate of b) or --registration dataset")
    try:
        decision = json.load(open(a.foot_decision, encoding='utf-8')) if a.foot_decision else None
        rec = eb.edge_bias_record(b_mm, sigma, a.registration_sd_mm, registration, source, decision, a.b_end_mm)
    except ValueError as e:
        raise SystemExit(f'no file written: {e}')
    json.dump(rec, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print((f"b_end = {rec['b_end_mm']:+.3f} mm, " if rec.get('b_end_mm') is not None else '') + f"b = {rec['b_mm']:+.3f} mm, sigma_edge = {rec['sigma_edge_mm']:.3f} mm, registration {rec['registration']}"
          + ('' if rec['registration_sd_mm'] is None else f" (SD {rec['registration_sd_mm']:.2f} mm)") + f' -> {a.out}')


if __name__ == '__main__':
    main()
