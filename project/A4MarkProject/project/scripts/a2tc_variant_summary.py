"""How far the A2-TC variants move the masks against M2 (analysis plan "A2 两端延伸到趾尖贴地带": tc, n0 and the report-only sensitivity variants).  CPU, no scan, not a criterion.

Per set (a run folder of `a2_feet_masks.py --toe-contact --sensitivity` or `a2_foot3d_masks.py --toe-contact`) and variant: the number of views whose mask differs from M2, the pixels that differ (mean and max per view),
and the toe-class mean shift of the applied shift minus that of M2 (`a2_views.json`, mm, positive = the variant's mask is wider than M2's at the toe), averaged over the views where both are defined.

    python scripts/a2tc_variant_summary.py label=<run folder> [label=<run folder> ...] [--frame hi|480] --out <dir>

`--frame hi` (default) reads `masks_hi.zip` (the rectified 1080 x 1920 frame of the C5 / P01 / P02 photographs, about 0.25 mm per pixel) where the run has it, else `masks_480.zip` (the 480-wide frame that B4 reads, about 1 mm per
pixel; Foot3D only has this one, its native 480 x 640 frame); `--frame 480` always reads `masks_480.zip`.
"""
import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np


def read_zip(path):
    z = zipfile.ZipFile(path)
    return {n: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for n in z.namelist() if n.endswith('.png')}


def find_zip(folder, frame='hi'):
    for n in (('masks_hi.zip', 'masks_480.zip') if frame == 'hi' else ('masks_480.zip',)):
        if (folder / n).exists():
            return folder / n
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('runs', nargs='+', help='label=run folder')
    ap.add_argument('--frame', choices=('hi', '480'), default='hi')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for item in a.runs:
        label, path = item.split('=', 1)
        run = Path(path)
        base = read_zip(find_zip(run / 'm2', a.frame))
        base_views = json.loads((run / 'm2' / 'a2_views.json').read_text())['views']
        res[label] = {}
        for p in sorted(run.iterdir()):
            if not p.is_dir() or p.name == 'm2' or find_zip(p, a.frame) is None:
                continue
            m = read_zip(find_zip(p, a.frame))
            views = json.loads((p / 'a2_views.json').read_text())['views']
            diff = {k: int((m[k] != base[k]).sum()) for k in base}
            dt = []
            for k, v in views.items():
                b = base_views[k]
                if v.get('ok') and b.get('ok') and v['classes']['toe']['mean_mm'] is not None and b['classes']['toe']['mean_mm'] is not None:
                    dt.append(v['classes']['toe']['mean_mm'] - b['classes']['toe']['mean_mm'])
            ch = [d for d in diff.values() if d]
            res[label][p.name] = dict(n_views=len(diff), n_changed=len(ch), pixels_total=int(sum(ch)), pixels_mean_changed=float(np.mean(ch)) if ch else 0.0, pixels_max=int(max(ch)) if ch else 0,
                                      toe_shift_minus_m2_mean_mm=float(np.mean(dt)) if dt else None, toe_shift_minus_m2_min_mm=float(np.min(dt)) if dt else None, toe_shift_minus_m2_max_mm=float(np.max(dt)) if dt else None,
                                      n_views_toe_defined=len(dt))
    L = ['# A2-TC variants against M2 (mask differences)', '', 'Pixel differences are in the frame selected by `--frame` (hi: rectified 1080 x 1920, about 0.25 mm per pixel, for C5 / P01 / P02, Foot3D has only its 480 x 640 frame, about 1 mm per pixel; 480: the 480-wide frame of B4, about 1 mm per pixel).  Toe shift: toe-class mean of the applied shift of the variant minus that of M2, mm, mean (min..max) over views.', '']
    for label, vs in res.items():
        L += [f'## {label}', '', '| variant | views | views changed | pixels total | pixels per changed view (mean / max) | toe shift minus M2, mm |', '|---|---:|---:|---:|---:|---|']
        for name, r in vs.items():
            ts = '-' if r['toe_shift_minus_m2_mean_mm'] is None else f"{r['toe_shift_minus_m2_mean_mm']:+.3f} ({r['toe_shift_minus_m2_min_mm']:+.2f}..{r['toe_shift_minus_m2_max_mm']:+.2f})"
            L.append(f"| {name} | {r['n_views']} | {r['n_changed']} | {r['pixels_total']} | {r['pixels_mean_changed']:.0f} / {r['pixels_max']} | {ts} |")
        L.append('')
    (out / 'variants.json').write_text(json.dumps(res, indent=1))
    (out / 'variants.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
