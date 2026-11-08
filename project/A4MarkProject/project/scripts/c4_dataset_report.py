"""Summary report of a generated G-tier synthetic benchmark (C4): python scripts/c4_dataset_report.py <DIR> [<DIR> ...] --out <OUT>

Each <DIR> is a generate.py output (a shard); samples are read from all of them. Runs synthetic_benchmark.check_sample.check on
every sample and reports: pass count, detected corners and blocks per view, contour noise, and how stable the measured
ground-truth sizes are across the samples of one foot (placement on the paper must not change FL, FW, ...) and between a foot and
its mirror image (mirror invariance of the size algorithm on the generated samples).
"""
import argparse
import collections
import hashlib
import json
import os
import platform
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synthetic_benchmark.check_sample import VIEWS, check  # noqa: E402

SIZES = ['FL', 'FW', 'BW', 'BG', 'IG', 'IH', 'AL', 'HW']


def sample_hash(d):
    """SHA-256 of a sample's content, independent of how npz/png files were compressed: JSON files byte for byte, npz arrays
    (sorted by key, dtype, shape and bytes), PNG masks as decoded pixels."""
    import cv2
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            path = os.path.join(root, f)
            h.update(os.path.relpath(path, d).replace(os.sep, '/').encode())
            if f.endswith('.json'):
                h.update(open(path, 'rb').read())
            elif f.endswith('.npz'):
                z = np.load(path)
                for k in sorted(z.files):
                    a = np.ascontiguousarray(z[k])
                    h.update(f'{k}|{a.dtype}|{a.shape}'.encode())
                    h.update(a.tobytes())
            elif f.endswith('.png'):
                a = np.ascontiguousarray(cv2.imread(path, cv2.IMREAD_UNCHANGED))
                h.update(f'{a.dtype}|{a.shape}'.encode())
                h.update(a.tobytes())
    return h.hexdigest()


def dir_size_mb(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    samples = []
    for d in a.dirs:
        for rec in json.load(open(os.path.join(d, 'index.json'))):
            samples.append((os.path.join(d, rec['name']), rec))
    rows, bad = [], []
    for path, rec in samples:
        ok, rep, meas = check(path)
        m = json.load(open(os.path.join(path, 'measurements.json')))
        if not ok:
            bad.append(rec['name'])
        rows.append(dict(name=rec['name'], scan=rec['scan_id'], variant=rec['variant'], footedness=rec['footedness'], split=rec['split'],
                         ok=bool(ok), rep=rep, sizes={k: m.get(k) for k in SIZES}, flags=m.get('qc', {}).get('flags', []),
                         toe2=m.get('qc', {}).get('toe2_method'), floor_offset=m.get('qc', {}).get('floor_offset'),
                         toe2_split='toe2_split' in m.get('qc', {}).get('flags', []), toe2_edge='toe2_window_edge' in m.get('qc', {}).get('flags', []),
                         sky_agree=m.get('qc', {}).get('toe2_sky_agree'), toe2_r=m.get('qc', {}).get('toe2_r'),
                         leg_top_mm=rec['leg_top_mm'], seed=rec['seed'], mb=dir_size_mb(path), sha256=sample_hash(path)))
    n = len(rows)
    lines = ['# C4 synthetic benchmark (G tier): sample report', '',
             f'{n} samples from {len(a.dirs)} shard(s); check_sample passed {n - len(bad)}/{n}'
             + ('' if not bad else '; failed: ' + ', '.join(bad)), '']
    cnt = collections.Counter((r['variant'], r['footedness']) for r in rows)
    lines.append('variants (variant, footedness): ' + ', '.join(f'{k[0]}/{k[1]} {v}' for k, v in sorted(cnt.items())))
    cs = collections.Counter(r['split'] for r in rows)
    lines.append('splits (by scan id): ' + ', '.join(f'{k} {v}' for k, v in sorted(cs.items())))
    lines += [f'disk: {sum(r["mb"] for r in rows):.0f} MB total, {np.mean([r["mb"] for r in rows]):.2f} MB per sample', '']
    lines += ['## detections and contours per view', '',
              '| view | detected corners min / median / max | blocks seen (2 / 3 / 4) | contour noise RMS px median / max | attribution p95 px median / max | foot share median |',
              '|---|---|---|---|---|---|']
    res = {}
    for v in VIEWS:
        det = np.array([r['rep'][v]['n_detected'] for r in rows])
        nb = collections.Counter(len(r['rep'][v]['blocks']) for r in rows)
        noise = np.array([r['rep'][v]['contour_noise_rms_px'] for r in rows])
        att = np.array([r['rep'][v]['attribution_px_p95'] for r in rows])
        sh = np.array([r['rep'][v]['share_foot'] for r in rows])
        res[v] = dict(det_min=int(det.min()), det_med=float(np.median(det)), det_max=int(det.max()), blocks=dict(nb),
                      noise_med=float(np.median(noise)), noise_max=float(noise.max()), att_med=float(np.median(att)), att_max=float(att.max()))
        lines.append(f'| {v} | {det.min()} / {np.median(det):.0f} / {det.max()} | {nb.get(2, 0)} / {nb.get(3, 0)} / {nb.get(4, 0)} | '
                     f'{np.median(noise):.2f} / {noise.max():.2f} | {np.median(att):.1f} / {att.max():.1f} | {np.median(sh):.2f} |')
    # truth stability
    by = collections.defaultdict(list)
    for r in rows:
        by[(r['scan'], r['variant'])].append(r)
    lines += ['', '## measured truth: stability over the samples of one foot', '',
              'Range (max - min) of each size over the samples of a foot and variant, i.e. what placing the same foot differently on the paper does '
              'to the spec-v2 measurement (random yaw up to 10 degrees and offsets). Median / max over the %d foot-variants (mm).' % len(by), '',
              '| size | median range | max range | foot-variants with range > 0.3 mm |', '|---|---|---|---|']
    stab = {}
    for s in SIZES:
        rng = np.array([np.ptp([r['sizes'][s] for r in g if r['sizes'][s] is not None]) for g in by.values()])
        stab[s] = dict(med=float(np.median(rng)), max=float(rng.max()), over=int((rng > 0.3).sum()), n=len(rng))
        lines.append(f'| {s} | {np.median(rng):.3f} | {rng.max():.3f} | {int((rng > 0.3).sum())} / {len(rng)} |')
    worst = sorted(((np.ptp([r['sizes']['FW'] for r in g]), k) for k, g in by.items()), reverse=True)[:3]
    lines.append('')
    lines.append('largest FW ranges: ' + ', '.join(f'{k[0]}/{k[1]} {v:.3f} mm' for v, k in worst))
    # the same ranges without the feet whose second toe is split (toe2_split, spec v2.4); a foot is split when any of its samples is
    split_feet = sorted({k for k, g in by.items() if any(r['toe2_split'] for r in g)})
    split_samples = sum(r['toe2_split'] for r in rows)
    lines += ['', f'### with and without split feet', '',
              f'Samples with a split second toe (toe2_split): {split_samples} of {n}; feet (scan/variant) with at least one: '
              + (', '.join(f'{k[0]}/{k[1]} ({sum(r["toe2_split"] for r in by[k])} of {len(by[k])})' for k in split_feet) or 'none') + '.', '',
              '| size | foot-variants over 0.3 mm, all | foot-variants over 0.3 mm, without split feet | max range, all | max range, without split feet |', '|---|---|---|---|---|']
    stab_ns = {}
    for s in SIZES:
        rng_all = {k: np.ptp([r['sizes'][s] for r in g if r['sizes'][s] is not None]) for k, g in by.items()}
        rng_ns = {k: v for k, v in rng_all.items() if k not in split_feet}
        stab_ns[s] = dict(over_all=int(sum(v > 0.3 for v in rng_all.values())), n_all=len(rng_all), over=int(sum(v > 0.3 for v in rng_ns.values())), n=len(rng_ns),
                          max_all=float(max(rng_all.values())), max=float(max(rng_ns.values())) if rng_ns else None,
                          over_feet_all=[f'{k[0]}/{k[1]}' for k, v in rng_all.items() if v > 0.3])
        lines.append(f'| {s} | {stab_ns[s]["over_all"]} / {len(rng_all)} | {stab_ns[s]["over"]} / {len(rng_ns)} | {max(rng_all.values()):.3f} | '
                     + (f'{max(rng_ns.values()):.3f}' if rng_ns else '-') + ' |')
    over_fl_fw = {s: stab_ns[s]['over_feet_all'] for s in ('FL', 'FW')}
    lines.append('')
    lines.append('foot-variants over 0.3 mm: ' + '; '.join(f'{s} {", ".join(v) or "none"}' for s, v in over_fl_fw.items()))
    # mirror
    lines += ['', '## mirror invariance on generated samples', '',
              'Median size of the original foot vs its mirror image (mm, max |difference| over scans).', '',
              '| size | max abs median difference | scans > 0.3 mm |', '|---|---|---|']
    scans = sorted({r['scan'] for r in rows})
    mir = {}
    for s in SIZES:
        diffs = []
        for sc in scans:
            if (sc, 'orig') in by and (sc, 'mirror') in by:
                diffs.append(abs(np.median([r['sizes'][s] for r in by[(sc, 'orig')]]) - np.median([r['sizes'][s] for r in by[(sc, 'mirror')]])))
        diffs = np.array(diffs)
        if len(diffs):
            mir[s] = dict(max=float(diffs.max()), over=int((diffs > 0.3).sum()), n=len(diffs))
            lines.append(f'| {s} | {diffs.max():.3f} | {int((diffs > 0.3).sum())} / {len(diffs)} |')
    fl = collections.Counter(f for r in rows for f in r['flags'])
    lines += ['', 'size-algorithm flags over the samples: ' + (', '.join(f'{k} {v}' for k, v in sorted(fl.items())) or 'none')]
    t2 = collections.Counter(r['toe2'] for r in rows)
    fo = np.array([r['floor_offset'] for r in rows if r['floor_offset'] is not None], float)
    lines.append('second-toe method of the truth measurement: ' + ', '.join(f'{k} {v}' for k, v in sorted(t2.items(), key=lambda kv: str(kv[0]))))
    edge_samples = [r['name'] for r in rows if r['toe2_edge']]
    lines.append(f'samples with toe2_window_edge: {len(edge_samples)} of {n}' + (f' ({", ".join(edge_samples[:12])}{" ..." if len(edge_samples) > 12 else ""})' if edge_samples else ''))
    if len(fo):
        lines.append(f'plantar contact height z_c above the sample floor (the sample is placed with its lowest point at z=0), mm: '
                     f'median {np.median(fo):.2f}, p5 {np.percentile(fo, 5):.2f}, p95 {np.percentile(fo, 95):.2f}, max {fo.max():.2f}')
    with open(os.path.join(a.out, 'sample_hashes.csv'), 'w') as fh:
        fh.write('name,seed,sha256\n')
        for r in sorted(rows, key=lambda r: r['name']):
            fh.write(f"{r['name']},{r['seed']},{r['sha256']}\n")
    import cv2
    import scipy
    env = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, opencv=cv2.__version__)
    json.dump(dict(n=n, n_bad=len(bad), env=env, bad=bad, views=res, stability=stab, stability_split=dict(split_feet=[f'{k[0]}/{k[1]}' for k in split_feet], split_samples=split_samples, by_size=stab_ns), mirror=mir, flags=dict(fl), toe2_methods={str(k): v for k, v in t2.items()}, rows=rows),
              open(os.path.join(a.out, 'c4_dataset_report.json'), 'w'), indent=1, default=float)
    lines += ['', 'environment: ' + ', '.join(f'{k} {v}' for k, v in env.items()), 'per-sample SHA-256: sample_hashes.csv']
    open(os.path.join(a.out, 'c4_dataset_report.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
