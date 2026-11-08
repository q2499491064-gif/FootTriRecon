"""Why does FOCUS-O fail with 3 views on Foot3D, and do other view-selection rules rescue it? (follow-up of C2)

Re-uses the C2 predictions (``preds_rot3``) and the official FOCUS-O optimisation; no network is run. For every case the
3-view subset is chosen by a different rule and fitted:

  cov      max-min viewing angle among the views whose predicted mask covers >= --min-coverage of the image
           (deployable: uses only the prediction; avoids foreshortened views the predictor misses)
  foundY   the FOUND ``restrict_views(3)`` rule: spread the cameras over the camera Y coordinate
  az0/az60 three cameras nearest to azimuths a0, a0 + 120, a0 + 240 degrees (a0 = 0 or 60), among covered views
  rand<k>  random triples (seeded) among covered views, minimum pairwise angle 30 degrees

The existing C2 rule (``ours``: max-min angle over all views) is the reference. Meshes go to
``<output>/meshes/<rule>/<case>/mesh.obj``; quality is judged elsewhere against the scan.

    python scripts/run_with_memory_guard.py -- python scripts/c2_failure_diagnosis.py --data-root outputs/data/foot3d_multiview \
        --c2-output outputs/c2_foot3d --output outputs/c2_diag --rules cov foundY az0 az60 rand0 rand1 rand2 rand3
"""
import argparse
import importlib
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
c2 = importlib.import_module('run_c2_foot3d')


def stem(name):
    return c2.stem(name)


def angles(centres, combo):
    d = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    return [np.degrees(np.arccos(np.clip(d[i] @ d[j], -1, 1))) for i, j in itertools.combinations(combo, 2)]


def max_min_angle(centres, allowed):
    best, best_val = None, -1.0
    for combo in itertools.combinations(allowed, 3):
        value = min(angles(centres, combo))
        if value > best_val:
            best, best_val = combo, value
    return list(best)


def found_y_rule(centres, n=3):
    """FOUND ``FootScanDataset.restrict_views``: drop the camera whose Y is closest to its neighbours until n remain."""
    order = sorted(range(len(centres)), key=lambda i: centres[i, 1])
    while len(order) > n:
        ys = centres[order, 1]
        gaps = [(abs(a - b) + abs(c - b)) / 2 for a, b, c in zip(ys, ys[1:], ys[2:])]
        order.pop(int(np.argmin(gaps)) + 1)
    return order


def azimuth_rule(centres, allowed, start_deg):
    azimuth = np.degrees(np.arctan2(centres[:, 1], centres[:, 0]))
    chosen = []
    for k in range(3):
        target = start_deg + 120 * k
        diff = np.abs((azimuth[allowed] - target + 180) % 360 - 180)
        for idx in np.argsort(diff):
            if allowed[idx] not in chosen:
                chosen.append(allowed[idx])
                break
    return chosen


def random_rule(centres, allowed, seed, min_angle=30.0):
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        combo = list(rng.choice(allowed, 3, replace=False))
        if min(angles(centres, combo)) >= min_angle:
            return combo
    return max_min_angle(centres, allowed)


def coverage(pred_dir, case, keys):
    out = []
    for key in keys:
        mask = cv2.imread(str(pred_dir / case / key / 'mask.png'), cv2.IMREAD_UNCHANGED)
        mask = mask[..., 0] if mask.ndim == 3 else mask
        out.append(float((mask > 0).mean()))
    return np.array(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--c2-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rot', type=int, default=3)
    parser.add_argument('--rules', nargs='*', default=['cov', 'foundY', 'az0', 'az60', 'rand0', 'rand1', 'rand2', 'rand3'])
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--min-coverage', type=float, default=0.03)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pred_dir = args.c2_output / f'preds_rot{args.rot}'
    cases = sorted(p.name for p in args.data_root.iterdir() if p.is_dir() and p.name.isdigit())
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    log = args.output / 'runs.jsonl'
    started = time.time()
    for case in cases:
        colmap = json.loads((args.data_root / case / 'colmap.json').read_text())
        keys = [stem(im['pth']) for im in colmap['images']]
        centres = np.array([im['C'] for im in colmap['images']], float).reshape(len(keys), 3)
        cover = coverage(pred_dir, case, keys)
        allowed = [i for i in range(len(keys)) if cover[i] >= args.min_coverage]
        for rule in args.rules:
            if rule == 'cov':
                chosen = max_min_angle(centres, allowed)
            elif rule == 'foundY':
                chosen = found_y_rule(centres)
            elif rule.startswith('az'):
                chosen = azimuth_rule(centres, allowed, float(rule[2:]))
            elif rule.startswith('rand'):
                chosen = random_rule(centres, allowed, seed=int(rule[4:]) * 1000 + int(case))
            else:
                raise ValueError(rule)
            chosen_keys = [keys[i] for i in chosen]
            mesh_out = args.output / 'meshes' / rule / case / 'mesh.obj'
            info = c2.run_focus_o(pred_dir, case, chosen_keys, args.output / 'work' / rule / case, mesh_out)
            if info is None:
                continue
            info.update(case=case, rule=rule, requested=chosen_keys, min_angle_deg=float(min(angles(centres, chosen))),
                        coverage=[float(cover[i]) for i in chosen])
            with log.open('a', encoding='utf-8') as f:
                f.write(json.dumps(info) + chr(10))
            print(f'{case} {rule}: {chosen_keys} views used {info["n_views"]}, min angle {info["min_angle_deg"]:.0f}, '
                  f'{info["seconds"]:.0f}s, {time.time() - started:.0f}s total', flush=True)
        c2.gc.collect()


if __name__ == '__main__':
    main()
