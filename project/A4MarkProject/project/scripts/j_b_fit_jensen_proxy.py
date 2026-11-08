"""J-b: Jensen gap of the fitted Foot3D meshes (side evidence for the C4 prior-shortening hypothesis; third-round spec, decision thread 2026-10-22).

FL is a convex functional of the shape (a maximum of linear functionals), so for a set of fits with vertex correspondence
    J = mean_i FL(V_i) - FL(mean_i V_i)  >= 0.
Here the sets are the 14 FOUND fits and the 14 FOCUS-O fits of the Foot3D Multiview scenes (FIND topology, metres, scene frame with the floor at z = 0).  The fits are aligned
by a generalised Procrustes iteration in the floor plane (rotation about the vertical axis + translation, no scale, z untouched, so the floor-referenced bands of the
specification see the same heights as in C3); all 14 scenes are left feet (C3 `footedness_inferred`), so no mirroring is needed.  FL and FW of every aligned fit and of
the mean mesh are measured with `measure_foot` (spec-v2.5, footedness 'left').  Reported:
  J_spec  = mean FL(aligned fit) - FL(mean mesh), with a bootstrap over fits (mean mesh recomputed per draw; `--boot-spec` draws, seed 0),
  J_proj  = the same with FL replaced by the extent of the vertices up to 40 mm above the floor along the heel-toe axis of the mean mesh (a maximum of linear functionals, so cheap: 10 000 draws, seed 0),
  where the gap sits: the extent along the axis split into its toe end (mean over fits of the foremost vertex minus the foremost vertex of the mean mesh) and its heel end.
This is a between-fit gap (the 14 persons differ), not the prior-induced gap J_a of the E4.1 spec (there the shape latents are drawn from the FIND training distribution):
it only shows whether a mean of FIND-topology fits is measurably shorter than the mean of the fits' lengths.  J_a needs the FIND decoder and runs locally (`j_a_find_jensen.py`).

    python scripts/j_b_fit_jensen_proxy.py --data <FootTriRecon-data> --c3 <results_c3.json> --out <dir> [--boot-spec 300] [--workers 4]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

N_BOOT_PROJ = 10000
PROJ_Z_MAX_MM = 40.0
GPA_ITER = 8
_STATE = {}


def kabsch_yaw(A, B):
    """Rotation about z + translation in xy taking A onto B (both (n, 3)); returns the moved copy of A (z untouched)."""
    ca, cb = A[:, :2].mean(0), B[:, :2].mean(0)
    H = (A[:, :2] - ca).T @ (B[:, :2] - cb)
    th = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    out = A.copy()
    out[:, :2] = (A[:, :2] - ca) @ R.T + cb
    return out


def gpa(Vs):
    ref = Vs[0]
    for _ in range(GPA_ITER):
        ref = np.mean([kabsch_yaw(V, ref) for V in Vs], 0)
    al = [kabsch_yaw(V, ref) for V in Vs]
    return al, np.mean(al, 0)


def measure(V, F, side):
    r = measure_foot(V, F, footedness=side, open_bottom='auto')
    ax = np.array(r['axis']['direction'], float)[:2]
    return dict(FL=float(r['FL']), FW=float(r['FW']), axis=ax, flags=list(r['qc']['flags']))


def _mean_measure(args):
    idx, side = args
    Va, F = _STATE['aligned'], _STATE['F']
    m = measure(np.mean([Va[i] for i in idx], 0), F, side)
    return m['FL'], m['FW']


def proj_extent(Vs_stack, ax, keep):
    s = Vs_stack[..., keep, :2] @ ax
    return s.max(-1) - s.min(-1)


def run_method(name, data, rows, workers, boot_spec):
    sids = [r['sid'] for r in rows]
    Vs, F = [], None
    for sid in sids:
        V, F = load_obj(str(data / 'paper_fits' / name / sid / 'mesh.obj'))
        Vs.append(V * 1000.0)
    side = rows[0]['footedness_inferred']
    assert all(r['footedness_inferred'] == side for r in rows), 'mixed footedness: mirroring would be needed'
    al, mean = gpa(Vs)
    ms = measure(mean, F, side)
    per = [measure(V, F, side) for V in al]
    c3 = np.array([r[name]['FL'] for r in rows])
    FL = np.array([p['FL'] for p in per])
    FW = np.array([p['FW'] for p in per])
    ax = ms['axis']
    res = dict(method=name, n=len(rows), sids=sids, footedness=side, FL_mean_of_fits=float(FL.mean()), FL_of_mean_mesh=ms['FL'], J_spec_FL=float(FL.mean() - ms['FL']),
               FW_mean_of_fits=float(FW.mean()), FW_of_mean_mesh=ms['FW'], J_spec_FW=float(FW.mean() - ms['FW']),
               max_abs_diff_FL_vs_C3=float(np.abs(FL - c3).max()), FL_sd_across_fits=float(FL.std(ddof=1)), mean_mesh_flags=ms['flags'],
               per_fit_FL=FL.tolist(), per_fit_FW=FW.tolist())
    Va = np.array(al)
    # J_proj with its bootstrap
    keep = mean[:, 2] <= PROJ_Z_MAX_MM    # the foot (the fits carry a stump of the leg above it); the vertex set is fixed by the mean mesh so that the correspondence is kept
    ext = proj_extent(Va, ax, keep)
    ext_mean = proj_extent(mean[None], ax, keep)[0]
    res['J_proj'] = float(ext.mean() - ext_mean)
    res['proj_extent_mean_of_fits'] = float(ext.mean())
    res['proj_extent_of_mean_mesh'] = float(ext_mean)
    rng = np.random.default_rng(0)
    sp = Va[:, keep, :2] @ ax
    bj = []
    for _ in range(N_BOOT_PROJ):
        ii = rng.integers(0, len(Va), len(Va))
        m_s = sp[ii].mean(0)
        bj.append(float((sp[ii].max(1) - sp[ii].min(1)).mean() - (m_s.max() - m_s.min())))
    res['J_proj_ci95'] = [float(np.percentile(bj, 2.5)), float(np.percentile(bj, 97.5))]
    # which end: toe-side vs heel-side extremes of the mean of the extremes vs the extremes of the mean
    res['J_proj_toe_end'] = float(sp.max(1).mean() - sp.mean(0).max())
    res['J_proj_heel_end'] = float(sp.mean(0).min() - sp.min(1).mean())
    if boot_spec > 0:
        _STATE.update(aligned=Va, F=F)
        rng = np.random.default_rng(0)
        draws = [(rng.integers(0, len(Va), len(Va)), side) for _ in range(boot_spec)]
        with Pool(workers) as pool:
            out = pool.map(_mean_measure, draws)
        bJ = np.array([FL[d[0]].mean() - o[0] for d, o in zip(draws, out)])
        bJw = np.array([FW[d[0]].mean() - o[1] for d, o in zip(draws, out)])
        res['J_spec_FL_ci95'] = [float(np.percentile(bJ, 2.5)), float(np.percentile(bJ, 97.5))]
        res['J_spec_FW_ci95'] = [float(np.percentile(bJw, 2.5)), float(np.percentile(bJw, 97.5))]
        res['boot_spec_draws'] = boot_spec
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--c3', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot-spec', type=int, default=300)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--methods', default='FOUND,FOCUS_O')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted(json.loads(Path(a.c3).read_text())['rows'], key=lambda r: r['sid'])
    res = {m: run_method(m, Path(a.data), rows, a.workers, a.boot_spec) for m in a.methods.split(',')}
    (out / 'j_b_fit_jensen_proxy.json').write_text(json.dumps(res, indent=1))
    L = ['# J-b: Jensen gap of the Foot3D fits (between-fit, side evidence)', '',
         'J = mean over fits of the measure - the measure of the mean mesh (GPA in the floor plane).  95%% intervals: bootstrap over fits (spec measure: %d draws; projected extent: %d, seed 0).' % (a.boot_spec, N_BOOT_PROJ), '',
         '| fits | n | mean FL | FL of mean mesh | J_spec(FL) | J_proj (axis extent) | toe end / heel end of J_proj | J_spec(FW) | SD of FL across fits |', '|---|---|---|---|---|---|---|---|---|']
    for m, r in res.items():
        ci = r.get('J_spec_FL_ci95')
        cw = r.get('J_spec_FW_ci95')
        L.append(f"| {m} | {r['n']} | {r['FL_mean_of_fits']:.2f} | {r['FL_of_mean_mesh']:.2f} | {r['J_spec_FL']:+.2f}" + (f" ({ci[0]:+.2f}..{ci[1]:+.2f})" if ci else '') +
                 f" | {r['J_proj']:+.2f} ({r['J_proj_ci95'][0]:+.2f}..{r['J_proj_ci95'][1]:+.2f}) | {r['J_proj_toe_end']:+.2f} / {r['J_proj_heel_end']:+.2f} | {r['J_spec_FW']:+.2f}" +
                 (f" ({cw[0]:+.2f}..{cw[1]:+.2f})" if cw else '') + f" | {r['FL_sd_across_fits']:.1f} |")
    (out / 'j_b_fit_jensen_proxy.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))
    for m, r in res.items():
        print(m, 'max |FL aligned - C3| =', round(r['max_abs_diff_FL_vs_C3'], 3), 'flags of the mean mesh:', r['mean_mesh_flags'])


if __name__ == '__main__':
    main()
