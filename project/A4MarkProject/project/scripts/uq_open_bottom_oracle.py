"""Where does the residual of the open-bottom rule (spec v2.5, 6.2a) come from?  UQ fBW closed scans opened as in `uq_open_bottom_validate.py` (O1@t, O2@t), the rule applied with
  const    the population constants z_arch (IG 8.9, D 8.6, IG_GB 10.7 mm, vertical z; the definition),
  oracle   the person's own arch-rim height measured on the closed mesh (what the constant stands for; not available for an open mesh),
  inplane  IG_GB only: the constant read as an in-plane height, i.e. the vertical cut at 10.7 * cos(tilt) of the oblique plane.
d = open (v2.5) - closed (contact band 4 mm).  Also the tilt of the IG_GB plane and the regression of d(const) on (person's z_arch - constant).

    python scripts/uq_open_bottom_oracle.py --data <FootTriRecon-data> --out <dir> [--t -0.95] [--workers 2] [--limit N]
"""
import argparse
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
from measurement.open_section import OPEN_DEFAULTS, section_girth_v25  # noqa: E402
from measurement.section_truth import plane_frame, planes_of  # noqa: E402
from uq_foot_prepare import read_ply_binary  # noqa: E402
from uq_open_bottom_validate import ARCH_PLANES, arch_rim_height, closed_girth, make_o1, make_o2, medial_contact, medial_dir_of  # noqa: E402


def one(args):
    path, pid, t = args
    V, F = read_ply_binary(path)
    m = measure_foot(V, F, footedness='right')
    V = V.copy()
    V[:, 2] -= m['qc']['floor_offset']
    m = measure_foot(V, F, footedness='right')
    planes = planes_of(m)
    L = m['FL']
    md = {n: medial_dir_of(planes[n], m) for n in ARCH_PLANES}
    V2, F2, _ = make_o2(V, F, m, t)
    opened = {'O1': make_o1(V, F, t), 'O2': (V2, F2)}
    res = dict(pid=pid, rows={})
    for n in ARCH_PLANES:
        pl = planes[n]
        ewz = float(plane_frame(pl)[2])
        zc = arch_rim_height(V, F, pl, L, md[n])
        g0 = float(closed_girth(V, F, pl, L, 4.0))
        touch = medial_contact(V, F, pl, L, md[n], 1.0)
        for name, (Vv, Fv) in opened.items():
            def g(params):
                r = section_girth_v25(Vv, Fv, pl, L, tag=n, medial_dir=md[n], mesh_open=True, params=params)
                return float(r['girth']), bool(r['girth_open_arch_rule'])
            gc, fc = g(None)
            row = dict(plane=n, variant=name, ewz=ewz, z_person=float(zc), touch1=float(touch), closed=g0, const=gc - g0, fired=fc)
            if np.isfinite(zc):
                go, fo = g(dict(arch_cut_mm={n: float(zc)}))
                row.update(oracle=go - g0, fired_oracle=fo)
            if n == 'IG_GB':
                gi, fi = g(dict(arch_cut_mm={n: OPEN_DEFAULTS['arch_cut_mm'][n] * ewz}))
                row.update(inplane=gi - g0)
            res['rows'][f'{n}|{name}'] = row
    return res


def summ(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), med_abs=float(np.median(np.abs(x))), max_abs=float(np.abs(x).max()), rms=float(np.sqrt(np.mean(x ** 2))), n_over_1_5=int((np.abs(x) > 1.5).sum()))


def fmt(s):
    return '-' if s is None else f"{s['mean']:+.2f} / {s['med_abs']:.2f} / {s['max_abs']:.2f} / {s['rms']:.2f} ({s['n_over_1_5']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--t', type=float, default=-0.95)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = [r for r in json.load(open(os.path.join(a.data, 'UQ_foot/manifest.json'))) if r['loading'] == 'fBW' and r['qc_ok']]
    if a.limit:
        man = man[:a.limit]
    with Pool(a.workers) as pool:
        res = pool.map(one, [(os.path.join(a.data, 'UQ_foot/meshes', r['mesh']), r['pid'], a.t) for r in man], chunksize=1)
    json.dump(res, open(os.path.join(a.out, 'oracle.json'), 'w'))
    rows = {}
    for r in res:
        for k, v in r['rows'].items():
            rows.setdefault(k, []).append(v)
    L = [f'# Residual of the open-bottom rule on UQ fBW: population constant against the person\'s own arch-rim height (n_z < {a.t})', '',
         'd = open (v2.5) - closed, mm, contact band 4 mm.  Cells: mean / median abs / max abs / RMS (n with |d| > 1.5).', '',
         '| plane | opening | const (definition) | oracle (own z_arch) | const, flat feet only (medial contact z <= 1 mm) | const, others | in-plane reading (IG_GB) |', '|---|---|---|---|---|---|---|']
    out = {}
    for k, v in sorted(rows.items()):
        flat = [x['const'] for x in v if x['touch1'] > 0]
        rest = [x['const'] for x in v if not x['touch1'] > 0]
        cell = [fmt(summ([x['const'] for x in v])), fmt(summ([x.get('oracle') for x in v])), f"{fmt(summ(flat))} [{len(flat)}]", f"{fmt(summ(rest))} [{len(rest)}]",
                fmt(summ([x.get('inplane') for x in v])) if k.startswith('IG_GB') else '-']
        out[k] = dict(const=summ([x['const'] for x in v]), oracle=summ([x.get('oracle') for x in v]), flat=summ(flat), rest=summ(rest), inplane=summ([x.get('inplane') for x in v]))
        L.append(f"| {k.split('|')[0]} | {k.split('|')[1]} | " + ' | '.join(cell) + ' |')
    L += ['', '## z_arch of the persons (vertical z of the first hull vertex above the floor edge, medial) and the tilt of the plane', '',
          '| plane | z_arch p10 / median / p90 | cos(tilt) p10 / median / p90 | z_arch / cos(tilt) median |', '|---|---|---|---|']
    for n in ARCH_PLANES:
        v = [x for x in rows[f'{n}|O2'] if np.isfinite(x['z_person'])]
        z, e = np.array([x['z_person'] for x in v]), np.array([x['ewz'] for x in v])
        L.append(f"| {n} | {np.percentile(z, 10):.1f} / {np.median(z):.1f} / {np.percentile(z, 90):.1f} | {np.percentile(e, 10):.3f} / {np.median(e):.3f} / {np.percentile(e, 90):.3f} | {np.median(z / e):.1f} |")
    L += ['', '## Regression of d(const) on (person\'s z_arch - constant), O2', '', '| plane | slope mm/mm | intercept | R2 | n |', '|---|---|---|---|---|']
    for n in ARCH_PLANES:
        v = [x for x in rows[f'{n}|O2'] if np.isfinite(x['z_person'])]
        dz = np.array([x['z_person'] - OPEN_DEFAULTS['arch_cut_mm'][n] for x in v])
        d = np.array([x['const'] for x in v])
        b, a0 = np.polyfit(dz, d, 1)
        r2 = 1 - np.sum((d - (b * dz + a0)) ** 2) / np.sum((d - d.mean()) ** 2)
        L.append(f'| {n} | {b:+.2f} | {a0:+.2f} | {r2:.2f} | {len(v)} |')
        out[f'{n}|reg'] = dict(slope=float(b), intercept=float(a0), r2=float(r2), n=len(v))
    open(os.path.join(a.out, 'oracle_report.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(out, open(os.path.join(a.out, 'oracle_summary.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
