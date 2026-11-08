"""Ink-footprint rule (spec v2.5, 6.2b) on dense meshes: delete vs tangent form of the closure (`ink_close_mode`), per opening group.

The UQ meshes of the data repository are simplified (edge median 3.3 mm).  The point deletion of 6.2b works on section vertices, and the synthetic walls of `uq_ink_validate.py` have edges that run
from the floor to the arch rim without a vertex in between, so on those meshes `delete` drops a whole low stretch that a scan mesh (edges ~ 1-2 mm) would keep as vertices just above the band.  Here the
closed scan is subdivided to edges <= h first (closed truth, footprint and openings all at the same density), the openings are built from it and subdivided again (the walls), and both forms of the
closure are run on the same sections.

    python scripts/uq_ink_dense.py --data <FootTriRecon-data> --out <dir> [--h 1.5] [--workers 1] [--limit N] [--stride k] [--report-only]

One scan needs 6-10 GB at h = 2.0 (a 10 GB worker was OOM-killed beside a second one on a 16 GB machine): one worker; the per-scan files in <dir>/scans make a rerun resume and `--report-only` report on the finished scans.

Rows per (scan, opening, plane, form, eps, motion): d = girth(open + ink) - girth(closed, v2.4), mm.  Groups: no wall = O3, O1@-0.95; wall = O2@-0.95, O4a, O4b.
"""
import argparse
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
from measurement.ink_section import Footprint, girth_ink, open_section_points, remove_ground, rigid_perturbation  # noqa: E402
from measurement.section_truth import planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_ink_validate import make_o4  # noqa: E402
from uq_open_bottom_validate import closed_girth, make_o1, make_o2, make_o3, medial_dir_of  # noqa: E402

ARCH = ('IG', 'D', 'IG_GB')
EPS = (0.5, 1.0, 2.0)
MOTIONS = (('ideal', 0.0, 0.0), ('restep3', 3.0, 2.0))
MODES = ('delete', 'tangent')
GROUPS = {'no_wall': ('O3', 'O1@-0.95'), 'wall': ('O2@-0.95', 'O4a', 'O4b')}
DADJ = 15.0


def subdivide(V, F, h):
    """Split every triangle with an edge > h into four (midpoints of its three edges) until all edges are <= h; neighbours may keep T-junctions, which a plane section does not mind."""
    V = np.asarray(V, float)
    F = np.asarray(F, int)
    for _ in range(10):
        e = np.stack([np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1), np.linalg.norm(V[F[:, 2]] - V[F[:, 1]], axis=1), np.linalg.norm(V[F[:, 0]] - V[F[:, 2]], axis=1)], 1)
        big = e.max(1) > h
        if not big.any():
            break
        B = F[big]
        ed = np.sort(np.stack([B[:, [0, 1]], B[:, [1, 2]], B[:, [2, 0]]], 1), axis=2)            # (nb, 3, 2)
        key = ed[:, :, 0] * len(V) + ed[:, :, 1]
        uk, inv = np.unique(key.ravel(), return_inverse=True)
        a_, b_ = uk // len(V), uk % len(V)
        mid = len(V) + inv.reshape(-1, 3)                                                       # ab, bc, ca
        V = np.vstack([V, 0.5 * (V[a_] + V[b_])])
        a, b, c = B[:, 0], B[:, 1], B[:, 2]
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        F = np.vstack([F[~big], np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1), np.stack([ab, bc, ca], 1)])
    return V, F


def one(args):
    path, pid, seed, h = args
    V0, F0 = read_ply_binary(path)
    m = measure_foot(V0, F0, footedness='right')
    V0 = V0.copy()
    V0[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V0, F0, footedness='right')
    planes, L = planes_of(m), m['FL']
    md = {n: medial_dir_of(planes[n], m) for n in ARCH}
    V, F = subdivide(V0, F0, h) if h else (V0, F0)
    closed = {n: float(closed_girth(V, F, planes[n], L, 4.0)) for n in ARCH}
    rng = np.random.default_rng(seed)
    fps = {}
    for eps in EPS:
        fp0 = Footprint.from_mesh_contact(V, F, eps)
        cen = np.c_[np.nonzero(fp0.mask)[1], np.nonzero(fp0.mask)[0]].mean(0) * fp0.res + [fp0.x0, fp0.y0]
        for name, mm, deg in MOTIONS:
            if mm == 0.0:
                fps[(eps, name, 0)] = fp0
            else:
                for j in range(2):
                    R, t = rigid_perturbation(rng, mm, deg, cen)
                    fps[(eps, name, j)] = fp0.with_transform(R, t)
    rows = []
    zc = max(m['qc']['floor_offset'], 0.0)
    builders = {'O3': lambda: make_o3(V, F, zc), 'O1@-0.95': lambda: make_o1(V, F, -0.95), 'O2@-0.95': lambda: make_o2(V, F, m, -0.95)[:2],
                'O4a': lambda: make_o4(V, F, -0.95, 5.0), 'O4b': lambda: make_o4(V, F, -0.95, 15.0)}
    for oname, build in builders.items():
        Vo, Fo = build()
        Fg = remove_ground(Vo, Fo, 0.0, 0.5)                    # the ground ring (large flat triangles) goes before the subdivision
        if h:
            Vo, Fg = subdivide(Vo, Fg, h)
        secs = {n: open_section_points(Vo, Fg, planes[n], L, 0.0) for n in ARCH}
        for (eps, name, j), fp in fps.items():
            for n in ARCH:
                if secs[n] is None:
                    continue
                for mode in MODES:
                    r = girth_ink(secs[n], fp, tag=n, medial_dir=md[n], d_adj=DADJ, far_scope='arch_medial', close_mode=mode)
                    rows.append([oname, n, mode, eps, name, j, r['girth'] - closed[n], int(r['arch_fill_suspected']), r['n_deleted']])
    return dict(pid=pid, rows=rows, n_vert=int(len(V)))


def stats(x):
    x = np.asarray(x, float)
    a = np.abs(x)
    return dict(n=len(x), mean=float(x.mean()), med=float(np.median(a)), p90=float(np.percentile(a, 90)), mx=float(a.max()), f15=float(100 * np.mean(a > 1.5)), rms=float(np.sqrt(np.mean(x ** 2))))


def report(res, h):
    rows = [(r['pid'],) + tuple(x) for r in res for x in r['rows']]

    def get(ops, plane, mode, eps, motion):
        return np.array([d for pid, o, n, md_, e, nm, j, d, fl, nd in rows if o in ops and n == plane and md_ == mode and e == eps and nm == motion])

    L = [f'# Ink-footprint rule on dense meshes (edges <= {h} mm; closed truth, footprint and openings at the same density): delete vs tangent closure, {len(res)} UQ fBW scans', '',
         'd = girth(open + ink) - girth(closed, v2.4), mm; eps 1.0 and D_adj 15 unless stated; cells mean / median |d| / P90 / max |d| / share above 1.5 mm / RMS.', '']
    for g, ops in GROUPS.items():
        L += [f'## {g} ({", ".join(ops)})', '', '| plane | form | mean | median | P90 | max | >1.5 mm | RMS |', '|---|---|---|---|---|---|---|---|']
        for n in ARCH:
            for mode in MODES:
                s = stats(get(ops, n, mode, 1.0, 'ideal'))
                L.append(f"| {n} | {mode} | {s['mean']:+.2f} | {s['med']:.2f} | {s['p90']:.2f} | {s['mx']:.2f} | {s['f15']:.1f} % | {s['rms']:.2f} |")
        for mode in MODES:
            s = stats(np.concatenate([get(ops, n, mode, 1.0, 'ideal') for n in ARCH]))
            L.append(f"| pooled | {mode} | {s['mean']:+.2f} | {s['med']:.2f} | {s['p90']:.2f} | {s['mx']:.2f} | {s['f15']:.1f} % | {s['rms']:.2f} |")
        L += ['', f'sigma candidates (RMS, mm): ideal eps 1.0 / ideal eps 0.5 / ideal eps 2.0 / 3 mm-2 deg re-step eps 1.0, and the largest', '',
              '| plane | form | eps 1.0 | eps 0.5 | eps 2.0 | re-step 3 mm / 2 deg | largest |', '|---|---|---|---|---|---|---|']
        for n in ARCH:
            for mode in MODES:
                r = [stats(get(ops, n, mode, e, mo))['rms'] for e, mo in ((1.0, 'ideal'), (0.5, 'ideal'), (2.0, 'ideal'), (1.0, 'restep3'))]
                L.append(f'| {n} | {mode} | ' + ' | '.join(f'{x:.2f}' for x in r) + f' | {max(r):.2f} |')
        L.append('')
    L += ['## delete minus tangent, per scan and section (same sections)', '', '| group | plane | mean(d_delete - d_tangent) | RMS difference | RMS delete | RMS tangent | median delete | median tangent |', '|---|---|---|---|---|---|---|---|']
    for g, ops in GROUPS.items():
        for n in ARCH:
            a, b = get(ops, n, 'delete', 1.0, 'ideal'), get(ops, n, 'tangent', 1.0, 'ideal')
            L.append(f'| {g} | {n} | {np.mean(a - b):+.3f} | {np.sqrt(np.mean((a - b) ** 2)):.3f} | {np.sqrt(np.mean(a ** 2)):.2f} | {np.sqrt(np.mean(b ** 2)):.2f} | {np.median(np.abs(a)):.2f} | {np.median(np.abs(b)):.2f} |')
    L += ['', '## per opening (eps 1.0, ideal): mean / median |d| / max |d| / RMS', '', '| opening | plane | delete | tangent |', '|---|---|---|---|']
    for o in GROUPS['no_wall'] + GROUPS['wall']:
        for n in ARCH:
            c = []
            for mode in MODES:
                s = stats(get((o,), n, mode, 1.0, 'ideal'))
                c.append(f"{s['mean']:+.2f} / {s['med']:.2f} / {s['mx']:.2f} / {s['rms']:.2f}")
            L.append(f'| {o} | {n} | ' + ' | '.join(c) + ' |')
    return L


def run_scan(args):
    """One scan -> its own file (a killed worker loses only that scan, and a rerun skips the finished ones)."""
    path, pid, seed, h, out = args
    f = os.path.join(out, f'{pid}.json.gz')
    if os.path.exists(f):
        return pid, 'cached'
    r = one((path, pid, seed, h))
    tmp = f + '.tmp'
    json.dump(r, gzip.open(tmp, 'wt'))
    os.replace(tmp, f)
    return pid, 'ok'


def load_scans(d):
    return [json.load(gzip.open(os.path.join(d, f), 'rt')) for f in sorted(os.listdir(d)) if f.endswith('.json.gz')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--h', type=float, default=1.5, help='largest edge of the subdivided meshes, mm (0 = the simplified mesh as stored)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--report-only', action='store_true', help='report on the scans finished so far')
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
    res = load_scans(sd)
    L = report(res, a.h)
    open(os.path.join(a.out, 'ink_dense_report.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
