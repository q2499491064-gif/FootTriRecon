"""B4 FL / FW (point estimates) on the base masks and on the A2 masks (`a2_feet_masks.py`) of one photo set, and the change.  CPU.

Same B4 call as `sam_native_eval.py --set c5` (`b4_point`): the 480 x 640 frame, cameras and view sigmas of the B4 inputs, `measure_direct` without Monte Carlo.  Per group FL, FW with the base masks and with the A2 masks
brought back to the 480 x 640 frame (`masks_480.zip`; `--hi` also the A2 masks in the rectified frame, scale 3), the change (A2 - base), the within-foot SD of the groups of the same foot (df-weighted, groups with a point
estimate in both runs), and - with `--truth FL FW` (a scan reference of the foot, for a set whose groups all show one foot) - the error against it.

    python scripts/a2_b4_eval.py --data <FootTriRecon-data> --b4-inputs derived/c5/b4_inputs --a2 <folder of a2_feet_masks.py> --out-json <file> [--workers 2] [--hi] [--truth 233.88 89.76] [--groups ...]
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from c5_b4_fl_variance import sd_ci, within  # noqa: E402
from sam_native_eval import b4_point  # noqa: E402

VIEWS = ('top', 'medial', 'lateral')


def masks_of(path, keys):
    z = zipfile.ZipFile(path)
    return {k: cv2.imdecode(np.frombuffer(z.read(f'{k}.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 0 for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--b4-inputs', required=True)
    ap.add_argument('--masks', default='masks_sam_leg.zip')
    ap.add_argument('--a2', required=True)
    ap.add_argument('--out-json', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--hi', action='store_true')
    ap.add_argument('--truth', nargs=2, type=float, default=None, metavar=('FL', 'FW'))
    ap.add_argument('--groups', nargs='*', default=None)
    a = ap.parse_args()
    from reconstruction.marked_a4_v2.env import require_pinned_opencv
    require_pinned_opencv()
    inputs = Path(a.data) / a.b4_inputs
    cams480 = json.loads((inputs / 'cameras.json').read_text())['cameras']
    camshi = json.loads((Path(a.a2) / 'cameras_hi.json').read_text())['cameras']
    info = json.loads((inputs / 'groups.json').read_text())
    groups = [g for g in sorted(cams480) if g in camshi and (not a.groups or g in a.groups)]
    keys = [f'{g}/{v}' for g in groups for v in VIEWS]
    base = masks_of(inputs / a.masks, keys)
    new480 = masks_of(Path(a.a2) / 'masks_480.zip', keys)
    variants = [('base', cams480, base, 1.0), ('a2', cams480, new480, 1.0)]
    if a.hi:
        variants.append(('a2_hi', camshi, masks_of(Path(a.a2) / 'masks_hi.zip', keys), 3.0))
    jobs = [(name, g, cj[g], [masks[f'{g}/{v}'] for v in VIEWS], info[g], s, None) for g in groups for name, cj, masks, s in variants]
    runs = {}
    with Pool(a.workers) as pool:
        for i, (name, g, r) in enumerate(pool.imap_unordered(b4_point, jobs)):
            runs.setdefault(g, {})[name] = r
            print(f'{i + 1}/{len(jobs)} {g} {name}', 'error' if 'error' in r else f"FL {r['FL']:.2f} FW {r['FW']:.2f} {r['flags']}", flush=True)
    names = [v[0] for v in variants]
    usable = [g for g in groups if all('error' not in runs[g][n] for n in names)]
    out = dict(groups=usable, runs=runs, summary={})
    for q in ('FL', 'FW'):
        s = {}
        for n in names:
            sd, df, _ = within(usable, lambda g, n=n: runs[g][n][q])
            lo, hi = sd_ci(sd, df)
            s[n] = dict(mean=float(np.mean([runs[g][n][q] for g in usable])), within_sd=sd, df=df, ci95=[lo, hi])
            if a.truth:
                e = np.array([runs[g][n][q] for g in usable]) - a.truth[0 if q == 'FL' else 1]
                s[n]['error_vs_truth'] = dict(mean=float(e.mean()), per_group={g: float(x) for g, x in zip(usable, e)})
        for n in names[1:]:
            d = np.array([runs[g][n][q] - runs[g]['base'][q] for g in usable])
            s['diff_' + n] = dict(mean=float(d.mean()), median=float(np.median(d)), sd=float(d.std(ddof=1)) if len(d) > 1 else None, min=float(d.min()), max=float(d.max()),
                                  per_group={g: float(x) for g, x in zip(usable, d)})
        out['summary'][q] = s
    Path(a.out_json).write_text(json.dumps(out, indent=1))
    for q in ('FL', 'FW'):
        for n in names:
            x = out['summary'][q][n]
            print(q, n, f"mean {x['mean']:.2f}, within-foot SD {x['within_sd']:.2f} (df {x['df']})", f"error vs truth {x['error_vs_truth']['mean']:+.2f}" if a.truth else '')
        for n in names[1:]:
            d = out['summary'][q]['diff_' + n]
            print(q, 'diff', n, f"mean {d['mean']:+.2f}, median {d['median']:+.2f}, range {d['min']:+.2f}..{d['max']:+.2f}")


if __name__ == '__main__':
    main()
