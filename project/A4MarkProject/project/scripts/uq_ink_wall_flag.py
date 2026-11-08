"""Wall detector for the ink-footprint rule (`ink_wall_suspect`): features of the sections of the 25 x 5 dense openings of `uq_ink_dense.py`, per opening, plane and footprint.

A wall (the scanner closes the arch with a surface that runs from the arch rim down to the floor, far from the print) breaks the ink rule: the far low points are deleted, but the surface above them is the fill.
The features are computed on the medial half of the IG, D and IG_GB sections (the half where the rule deletes) from the section segments alone, so the same function runs on a real scan:

    far-low point  z <= z_footprint and signed distance to the print > d_adj
    run_mm         length of the section segments with both ends far-low        (the part of the wall inside the band, and low fill)
    wall_rise_mm   height above the band reached along a section polyline that ends in a far-low point (walked from that end while the height does not fall by more than 0.5 mm)
    wall_slope_deg slope of the line from that end to the top point

    python scripts/uq_ink_wall_flag.py --data <FootTriRecon-data> --out <dir> [--h 3.0] [--workers 2] [--limit N]
    python scripts/uq_ink_wall_flag.py --out <dir> --report-only [--dense <ink_dense dir>]   # features of the stored sections -> features.json.gz and wall_flag_report.md (criterion against the labels and |d|)
"""
import argparse
import glob
import gzip
import json
import os
import sys
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.ink_section import INK_DEFAULTS, Footprint, open_section_points, remove_ground, rigid_perturbation, wall_features, wall_suspect  # noqa: E402
from measurement.section_truth import planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_ink_dense import ARCH, DADJ, EPS, MOTIONS, subdivide  # noqa: E402
from uq_ink_validate import make_o4  # noqa: E402
from uq_open_bottom_validate import make_o1, make_o2, make_o3, medial_dir_of  # noqa: E402

def densify_segments(segs, h):
    """Split every section segment (n, 2, 3) into pieces of at most h: the same polyline as the section of the mesh subdivided to edges <= h (a plane section of a flat triangle is a straight segment), without
    building that mesh - the vertical walls of the O2 / O4 openings are long thin triangles and subdividing them takes 6-22 million vertices."""
    segs = np.asarray(segs, float)
    ln = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    k = np.maximum(np.ceil(ln / h).astype(int), 1)
    idx = np.repeat(np.arange(len(segs)), k)
    j = np.arange(len(idx)) - np.repeat(np.cumsum(k) - k, k)
    t0 = (j / k[idx])[:, None]
    t1 = ((j + 1) / k[idx])[:, None]
    a, b = segs[idx, 0], segs[idx, 1]
    return np.stack([a + t0 * (b - a), a + t1 * (b - a)], 1)


GROUPS = {'no_wall': ('O3', 'O1@-0.95'), 'wall': ('O2@-0.95', 'O4a', 'O4b')}


def one(args):
    """Build the openings of one scan and keep their IG / D / IG_GB sections (segments) and the footprints, so that features can be recomputed offline: dict for np.savez."""
    path, pid, seed, h = args
    V0, F0 = read_ply_binary(path)
    m = measure_foot(V0, F0, footedness='right')
    V0 = V0.copy()
    V0[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V0, F0, footedness='right')
    planes, L = planes_of(m), m['FL']
    md = {n: medial_dir_of(planes[n], m) for n in ARCH}
    V, F = subdivide(V0, F0, h) if h else (V0, F0)
    rng = np.random.default_rng(seed)
    meta = dict(pid=pid, n_vert=int(len(V)), md=md, fps=[], secs={})
    arr = {}
    fps = {}
    for eps in EPS:
        fp0 = Footprint.from_mesh_contact(V, F, eps)
        arr[f'mask|{eps}'] = np.packbits(fp0.mask)
        meta['fps'].append(dict(eps=eps, name='base', shape=list(fp0.mask.shape), x0=fp0.x0, y0=fp0.y0, res=fp0.res))
        cen = np.c_[np.nonzero(fp0.mask)[1], np.nonzero(fp0.mask)[0]].mean(0) * fp0.res + [fp0.x0, fp0.y0]
        for name, mm, deg in MOTIONS:
            if mm == 0.0:
                fps[(eps, name, 0)] = (fp0.R, fp0.t)
            else:
                for j in range(2):
                    R, t = rigid_perturbation(rng, mm, deg, cen)
                    fps[(eps, name, j)] = (R, t)
    meta['motions'] = [dict(eps=k[0], name=k[1], j=k[2], R=np.asarray(R).tolist(), t=np.asarray(t).tolist()) for k, (R, t) in fps.items()]
    zc = max(m['qc']['floor_offset'], 0.0)
    builders = {'O3': lambda: make_o3(V, F, zc), 'O1@-0.95': lambda: make_o1(V, F, -0.95), 'O2@-0.95': lambda: make_o2(V, F, m, -0.95)[:2],
                'O4a': lambda: make_o4(V, F, -0.95, 5.0), 'O4b': lambda: make_o4(V, F, -0.95, 15.0)}
    for oname, build in builders.items():
        Vo, Fo = build()
        Fg = remove_ground(Vo, Fo, 0.0, 0.5)
        for n in ARCH:
            sec = open_section_points(Vo, Fg, planes[n], L, 0.0)
            if sec is None:
                continue
            arr[f'segs|{oname}|{n}'] = np.asarray(densify_segments(sec['segs'], h) if h else sec['segs'], np.float32)
            meta['secs'][f'{oname}|{n}'] = dict(h=np.asarray(sec['h']).tolist(), origin=np.asarray(sec['origin']).tolist(), l_min=float(sec['l'].min()), l_max=float(sec['l'].max()))
    arr['meta'] = np.array(json.dumps(meta))
    return arr


def features(npz_path):
    """Feature rows of one stored scan: [opening, plane, eps, motion, j, run_mm, wall_rise_mm, wall_slope_deg, n_far_low, far_dist_max, n_free_far]."""
    z = np.load(npz_path)
    meta = json.loads(str(z['meta']))
    bases = {}
    for f in meta['fps']:
        mask = np.unpackbits(z[f"mask|{f['eps']}"])[:int(np.prod(f['shape']))].reshape(f['shape']).astype(bool)
        bases[f['eps']] = Footprint(mask, f['x0'], f['y0'], f['res'])
    rows = []
    for key, sm in meta['secs'].items():
        oname, n = key.split('|')
        sec = dict(segs=z[f'segs|{oname}|{n}'].astype(float), h=np.array(sm['h']), origin=np.array(sm['origin']), l=np.array([sm['l_min'], sm['l_max']]))
        for mo in meta['motions']:
            fp = bases[mo['eps']].with_transform(np.array(mo['R']), np.array(mo['t']))
            w = wall_features(sec, fp, tag=n, medial_dir=meta['md'][n], d_adj=DADJ)
            rows.append([oname, n, mo['eps'], mo['name'], mo['j'], w['run_mm'], w['wall_rise_mm'], w['wall_slope_deg'], w['n_far_low'], w['far_dist_max'], w['n_free_far']])
    return dict(pid=meta['pid'], n_vert=meta['n_vert'], rows=rows)


def run_scan(args):
    path, pid, seed, h, out = args
    f = os.path.join(out, f'{pid}.npz')
    if os.path.exists(f):
        return pid, 'cached'
    arr = one((path, pid, seed, h))
    tmp = f + '.tmp.npz'
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, f)
    return pid, 'ok'


def all_features(sd):
    return [features(os.path.join(sd, f)) for f in sorted(os.listdir(sd)) if f.endswith('.npz') and not f.endswith('.tmp.npz')]


COLS = ['opening', 'plane', 'eps', 'motion', 'j', 'run_mm', 'wall_rise_mm', 'wall_slope_deg', 'n_far_low', 'far_dist_max', 'n_free_far']
CANDIDATES = {'n_free_far >= 1': lambda f: f['n_free_far'] >= 1, 'run >= 10': lambda f: f['run_mm'] >= 10, 'run >= 15': lambda f: f['run_mm'] >= 15, 'run >= 20': lambda f: f['run_mm'] >= 20,
              'rise >= 1': lambda f: f['wall_rise_mm'] >= 1.0, 'rise >= 1 or run >= 20 (chosen)': lambda f: wall_suspect(f)}
OPENINGS = ('O3', 'O1@-0.95', 'O2@-0.95', 'O4a', 'O4b')
PLANES = ('IG', 'D', 'IG_GB')
JUDGED = ('IG', 'IG_GB')                      # the arch girths `measure_foot` returns; D is a development quantity


def report(res, dense_dir=None):
    """Markdown: features by opening, the candidate rules against the opening labels, the chosen rule by eps and re-step, its misses and (when the dense validation rows are given) against |d|."""
    F = {}
    for sc in res:
        for r in sc['rows']:
            d = dict(zip(COLS, r))
            F[(sc['pid'], d['opening'], d['plane'], d['eps'], d['motion'], d['j'])] = d
    cases = {}
    for k in F:
        cases.setdefault((k[0], k[1], k[3], k[4], k[5]), []).append(k)
    q = lambda v: ' / '.join(f'{x:.1f}' for x in np.percentile(v, [0, 50, 90, 100]))
    L = ['# ink_wall_suspect: wall features of the 25 x 5 dense openings', '',
         f'Sections of the openings of `uq_ink_dense.py` (25 UQ fBW scans, h = 3.0 mm), medial half of IG, D, IG_GB; {len(res)} scans, {len(F)} rows (opening x plane x eps 0.5 / 1 / 2 x ideal and 2 re-steps).  '
         'no_wall = O3, O1@-0.95; wall = O2@-0.95, O4a, O4b.', '', '## 1. Features by opening (min / median / P90 / max over eps and re-steps)', '',
         '| opening | plane | run_mm | wall_rise_mm | wall_slope_deg | share n_free_far >= 1 |', '|---|---|---|---|---|---|']
    for o in OPENINGS:
        for n in PLANES:
            R = [F[k] for k in F if k[1] == o and k[2] == n]
            L.append(f"| {o} | {n} | {q([r['run_mm'] for r in R])} | {q([r['wall_rise_mm'] for r in R])} | {q([r['wall_slope_deg'] for r in R])} | {100 * np.mean([r['n_free_far'] >= 1 for r in R]):.0f} % |")
    L += ['', f'## 2. Candidate rules: share of scan cases flagged (any of {" / ".join(JUDGED)}), by opening', '', '| rule | no_wall (n = %d) | O2@-0.95 | O4a | O4b |' % sum(1 for ck in cases if ck[1] in ('O3', 'O1@-0.95')), '|---|---|---|---|---|']
    for name, c in CANDIDATES.items():
        cells = []
        for ops in (('O3', 'O1@-0.95'), ('O2@-0.95',), ('O4a',), ('O4b',)):
            cs = [v for ck, v in cases.items() if ck[1] in ops]
            fl = [any(c(F[k]) for k in v if k[2] in JUDGED) for v in cs]
            cells.append(f'{100 * np.mean(fl):.1f} % ({sum(fl)}/{len(cs)})')
        L.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 3. Chosen rule (run >= %g mm or rise >= %g mm): by eps and re-step, misses, margins' % (INK_DEFAULTS['wall_run_mm'], INK_DEFAULTS['wall_rise_mm']), '', '| subset | no_wall flagged | wall flagged |', '|---|---|---|']
    def share(sel):
        out = []
        for ops in (('O3', 'O1@-0.95'), ('O2@-0.95', 'O4a', 'O4b')):
            cs = [v for ck, v in cases.items() if ck[1] in ops and sel(ck)]
            fl = [any(wall_suspect(F[k]) for k in v if k[2] in JUDGED) for v in cs]
            out.append(f'{sum(fl)} / {len(cs)}')
        return out
    for mo in ('ideal', 'restep3'):
        L.append(f'| {mo} | ' + ' | '.join(share(lambda ck, mo=mo: ck[3] == mo)) + ' |')
    for eps in (0.5, 1.0, 2.0):
        L.append(f'| eps {eps} | ' + ' | '.join(share(lambda ck, eps=eps: ck[2] == eps)) + ' |')
    nw = [max(F[k]['run_mm'] for k in v if k[2] in JUDGED) for ck, v in cases.items() if ck[1] in ('O3', 'O1@-0.95')]
    nwr = [max(F[k]['wall_rise_mm'] for k in v if k[2] in JUDGED) for ck, v in cases.items() if ck[1] in ('O3', 'O1@-0.95')]
    miss = sorted({(ck[0], ck[1]) for ck, v in cases.items() if ck[1] in ('O2@-0.95', 'O4a', 'O4b') and not any(wall_suspect(F[k]) for k in v if k[2] in JUDGED)})
    L += ['', f'- no_wall: largest run_mm of IG / IG_GB {max(nw):.1f} mm (threshold {INK_DEFAULTS["wall_run_mm"]:g}), largest wall_rise_mm {max(nwr):.1f} mm.',
          f'- missed wall cases (scan, opening): {miss}  ({sum(1 for ck, v in cases.items() if ck[1] in ("O2@-0.95", "O4a", "O4b") and not any(wall_suspect(F[k]) for k in v if k[2] in JUDGED))} cases).']
    if dense_dir:
        D = {}
        for f in glob.glob(os.path.join(dense_dir, 'scans', '*.json.gz')):
            x = json.load(gzip.open(f, 'rt'))
            for o, n, mode, eps, mo, j, d, afs, nd in x['rows']:
                if mode == 'tangent':
                    D[(x['pid'], o, n, eps, mo, j)] = d
        L += ['', '## 4. Against the error (d = open + ink - closed v2.4, `tangent`; IG and IG_GB rows)', '', '| subset | cases | cases with an error above 1.5 mm at IG or IG_GB | of those flagged |', '|---|---|---|---|']
        for lab, ops in (('no_wall', ('O3', 'O1@-0.95')), ('wall', ('O2@-0.95', 'O4a', 'O4b'))):
            cs = [(ck, v) for ck, v in cases.items() if ck[1] in ops]
            big = [(ck, v) for ck, v in cs if any(abs(D[k]) > 1.5 for k in v if k in D and k[2] in JUDGED)]
            L.append(f'| {lab} | {len(cs)} | {len(big)} | {sum(any(wall_suspect(F[k]) for k in v if k[2] in JUDGED) for ck, v in big)} / {len(big)} |')
        L += ['', 'In the no_wall cases a plane error above 1.5 mm comes from the contact-band convention of low arches (report 3.6), not from a wall; the rule does not and should not fire on them.']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--h', type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--stride', type=int, default=4, help='every k-th scan of the manifest: 4 gives the 25 scans of the dense validation')
    ap.add_argument('--report-only', action='store_true', help='features of the stored sections -> <out>/features.json.gz and <out>/wall_flag_report.md')
    ap.add_argument('--dense', help='ink_dense output dir (scans/*.json.gz) for the comparison with the errors')
    a = ap.parse_args()
    sd = os.path.join(a.out, 'scans')
    os.makedirs(sd, exist_ok=True)
    if not a.report_only:
        man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok']][::a.stride]
        if a.limit:
            man = man[:a.limit]
        jobs = [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid'], 2000 + i, a.h, sd) for i, r in enumerate(man)]
        with Pool(a.workers) as pool:
            for k, (pid, st) in enumerate(pool.imap_unordered(run_scan, jobs, chunksize=1)):
                print(f'{k + 1}/{len(jobs)} {pid} {st}', flush=True)
    res = all_features(sd)
    json.dump(res, gzip.open(os.path.join(a.out, 'features.json.gz'), 'wt'))
    open(os.path.join(a.out, 'wall_flag_report.md'), 'w').write(report(res, a.dense))
    print(f'{len(res)} scans, {sum(len(r["rows"]) for r in res)} rows')


if __name__ == '__main__':
    main()
