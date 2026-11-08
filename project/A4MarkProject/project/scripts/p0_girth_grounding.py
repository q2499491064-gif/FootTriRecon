"""P0 girth accuracy, step 1: how much of the narrow girths of the Foot3D 3-view fits is the ground convention (CPU).

For every case and every fit source the specification v2.4 measurement (`measurement.foot_measure`) is run in three ground conventions
and the signed error (fit - scan) of FL, FW, BW, BG, IG, IG_GB, IH, HW, TH, BH, HPH is taken:

    S  scene     fit and scan as they are (floor z = 0 of the dataset): the scan floats ~4.5 mm above it, the fit sinks below it and is cut by it
    C  contact   fit and scan each lowered by their own plantar contact height z_c (`qc.floor_offset`) before the measurement (= 1a of the plan:
                 both on their own contact surface; the contact-surface convention of the contract rehearsal)
    G  grounded  fit lowered by its own z_c (sole at z = 0, nothing cut), the scan left at z = 0 as the real ground (= 1b of the plan, truth not moved)

(C and G differ only in the treatment of the scan; with the scan lowered, 1b equals 1a.)  Footedness is inferred once from the scan.  The contact
height is the 0.5 % quantile of the measurement-point heights (spec 1.3), so a fit with a low point at the heel is lifted as a whole; the report
also gives z_c of fit and scan, and the girth of the lowered fit with the contact quantile 5 % (`--contact-q`) as a robustness variant.

    python scripts/p0_girth_grounding.py --data <FootTriRecon-data> --out <dir> [--workers 4]
"""
import argparse
import json
import os
import sys
import zipfile
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from measurement.foot_measure import DEFAULTS, measure_foot, measurement_points  # noqa: E402
from measurement.objio import gt_root, load_obj  # noqa: E402

QUANTITIES = ('FL', 'FW', 'BW', 'BG', 'IG', 'IG_GB', 'IH', 'HW', 'TH', 'BH', 'HPH', 'BG_allproj')
CASES = [f'{i:04d}' for i in range(35, 49)]
SOURCES = {                                       # name -> (zip relative to derived/c2_foot3d, folder in the zip)
    'focus_o_three': ('meshes_focus_o_three.zip', 'focus_o_three'),
    'multistart_selected': ('meshes_multistart_selected.zip', 'multistart_selected'),
    'found_three': ('meshes_found_three.zip', 'found_three'),
    'h2_focus_o': ('h2/meshes_h2_focus_o.zip', 'h2_focus_o'),
    'h2_control': ('h2/meshes_h2_control.zip', 'h2_control'),
    'h2_heel': ('h2/meshes_h2_heel.zip', 'h2_heel'),
    'h2_foot': ('h2/meshes_h2_foot.zip', 'h2_foot'),
}


def read_obj_bytes(data):
    v, f = [], []
    for line in data.decode('utf-8', 'ignore').splitlines():
        if line.startswith('v '):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('f '):
            f.append([int(x.split('/')[0]) - 1 for x in line.split()[1:4]])
    return np.array(v), np.array(f, int)


def values(m):
    out = {k: (float(m[k]) if m.get(k) is not None and np.isfinite(m[k]) else None) for k in QUANTITIES}
    out['floor_offset'] = float(m['qc']['floor_offset'])
    out['flags'] = list(m['qc']['flags'])
    return out


def measure(v, f, side, q):
    pts = measurement_points(v, f, DEFAULTS['resample_h'], q)
    return measure_foot(v, f, footedness=side, params=dict(contact_q=q), points=pts)


def run_case(args):
    data, case, contact_q = args
    try:
        root = os.path.join(data, 'derived', 'c2_foot3d')
        gv, gf = load_obj(os.path.join(gt_root(data), case, 'mesh.obj'))
        gv = gv * 1000.0
        pts = measurement_points(gv, gf, DEFAULTS['resample_h'], DEFAULTS['contact_q'])
        side = 'left' if measure_foot(gv, gf, points=pts)['medial_sign'] == -1 else 'right'
        truth_scene = measure_foot(gv, gf, footedness=side, points=pts)
        zc_t = float(truth_scene['qc']['floor_offset'])
        truth = {'scene': values(truth_scene), 'lowered': values(measure(gv - [0, 0, zc_t], gf, side, DEFAULTS['contact_q']))}
        rec = dict(case=case, side=side, truth=truth, fits={})
        for name, (zpath, folder) in SOURCES.items():
            with zipfile.ZipFile(os.path.join(root, zpath)) as z:
                member = f'{folder}/{case}/mesh.obj'
                if member not in z.namelist():
                    continue
                fv, ff = read_obj_bytes(z.read(member))
            fv = fv * 1000.0
            try:
                ms = measure(fv, ff, side, DEFAULTS['contact_q'])
                zc = float(ms['qc']['floor_offset'])
                rec['fits'][name] = dict(scene=values(ms), lowered=values(measure(fv - [0, 0, zc], ff, side, DEFAULTS['contact_q'])))
                if contact_q != DEFAULTS['contact_q']:
                    mq = measure(fv, ff, side, contact_q)
                    zq = float(mq['qc']['floor_offset'])
                    rec['fits'][name]['lowered_q'] = values(measure(fv - [0, 0, zq], ff, side, contact_q))
            except Exception as e:                                   # noqa: BLE001
                rec['fits'][name] = dict(error=str(e)[:200])
        return rec
    except Exception:                                                 # noqa: BLE001
        import traceback
        return dict(case=case, error=traceback.format_exc())


def stats(e):
    e = np.array([x for x in e if x is not None], float)
    if len(e) == 0:
        return None
    return dict(n=int(len(e)), mean=float(e.mean()), sd=float(e.std(ddof=1)) if len(e) > 1 else None, median=float(np.median(e)), mae=float(np.abs(e).mean()),
                max_abs=float(np.abs(e).max()))


def errors(recs, name, conv):
    """{quantity: [error per case]} of a convention: S, C or G."""
    out = {q: [] for q in QUANTITIES}
    for r in recs:
        f = r['fits'].get(name)
        if not f or 'error' in f:
            continue
        fit, tr = {'S': (f['scene'], r['truth']['scene']), 'C': (f['lowered'], r['truth']['lowered']), 'G': (f['lowered'], r['truth']['scene']),
                   'Cq': (f.get('lowered_q'), r['truth']['lowered'])}[conv]
        if fit is None:
            continue
        for q in QUANTITIES:
            if fit[q] is not None and tr[q] is not None:
                out[q].append(fit[q] - tr[q])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--contact-q', type=float, default=5.0, help='robustness variant: contact height = this quantile (%) instead of the specified 0.5 %')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as pool:
        recs = pool.map(run_case, [(a.data, c, a.contact_q) for c in CASES])
    for r in recs:
        if 'error' in r:
            print(r['case'], 'ERROR', r['error'][-300:])
    recs = [r for r in recs if 'error' not in r]
    json.dump(recs, open(os.path.join(a.out, 'p0_girth_grounding_cases.json'), 'w'), indent=1)
    sub = {'13 cases (all but 0042)': [r for r in recs if r['case'] != '0042'], '14 cases': recs}
    names = [n for n in SOURCES if any(n in r['fits'] for r in recs)]
    L = []
    res = {}
    for label, rs in sub.items():
        L += [f'## {label}', '']
        for conv, text in (('S', 'S scene: fit and scan as they are'), ('C', 'C contact (1a): fit and scan each lowered by its own z_c'), ('G', 'G grounded (1b): fit lowered by z_c, scan at z = 0'),
                           ('Cq', f'Cq contact with the {a.contact_q:g} % quantile for the fit (scan 0.5 %)')):
            L += [f'### {text}', '', '| source | ' + ' | '.join(f'{q} mean / sd / median / MAE' for q in ('FL', 'FW', 'BG', 'IG_GB', 'IG', 'IH')) + ' |', '|---|' + '---|' * 6]
            for n in names:
                e = errors(rs, n, conv)
                st = {q: stats(e[q]) for q in QUANTITIES}
                res.setdefault(label, {}).setdefault(conv, {})[n] = st
                cells = []
                for q in ('FL', 'FW', 'BG', 'IG_GB', 'IG', 'IH'):
                    s = st[q]
                    cells.append('-' if not s else f"{s['mean']:+.1f} / {s['sd'] if s['sd'] is not None else float('nan'):.1f} / {s['median']:+.1f} / {s['mae']:.1f}")
                L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
            L.append('')
    zc_f = {n: stats([r['fits'][n]['scene']['floor_offset'] for r in sub['14 cases'] if n in r['fits'] and 'error' not in r['fits'][n]]) for n in names}
    zc_t = stats([r['truth']['scene']['floor_offset'] for r in recs])
    L += ['## Contact height z_c (mm; > 0 floats above the floor, < 0 sinks into it)', '', '| source | mean | sd | median |', '|---|---:|---:|---:|', f"| scan | {zc_t['mean']:+.1f} | {zc_t['sd']:.1f} | {zc_t['median']:+.1f} |"]
    for n in names:
        s = zc_f[n]
        L.append(f"| {n} | {s['mean']:+.1f} | {s['sd']:.1f} | {s['median']:+.1f} |")
    json.dump(dict(stats=res, z_c=dict(scan=zc_t, fits=zc_f)), open(os.path.join(a.out, 'p0_girth_grounding.json'), 'w'), indent=1)
    open(os.path.join(a.out, 'p0_girth_grounding.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
