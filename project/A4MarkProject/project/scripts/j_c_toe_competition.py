"""J-c: how much do the toes compete for the front end of the foot?  (C4 control for the Jensen gap; third-round / fifth-round derivation, decision thread 2026-10-22.)

The acropodion is the frontmost point of the foot, so the front end of FL is a maximum over toes.  For two toes with forward extents X (hallux) and Y (second toe) the expected maximum exceeds the larger mean by (Clark, 1961)
    J_toe = theta * (phi(alpha) - |alpha| * Phi(-|alpha|)),   theta = SD(X - Y),  alpha = mean(X - Y) / theta.
Per foot this script measures the forward extent of the hallux and of the second toe along the axis of the specification (`measure_foot`, spec-v2.5):
  second toe  the landmark `toe2` of the specification (frontmost point of the second toe);
  hallux      the frontmost point whose medial coordinate lies between m(toe2) + 10 mm and m(M1) + 5 mm (medial of the second toe, up to the medial edge of the first metatarsal head), at heights up to 0.4 FL.
Delta = hallux - second toe (> 0: the hallux is longer).  Populations: Foot3D Multiview truth scans (14) and the UQ standing scans (100 persons, full body weight, right feet).  Reported per population: mean Delta, theta, alpha,
the Clark prediction, the empirical gap mean(max(X, Y)) - max(mean X, mean Y) (no normality assumed), which toe the acropodion belongs to, and bootstrap intervals (feet resampled, 10 000, seed 0).
Each population is also reported without the feet for which the specification flagged the second-toe landmark (`toe2_*` flags).

    python scripts/j_c_toe_competition.py --data <FootTriRecon-data> --out <dir>
"""
import argparse
import json
import sys
from math import erf, exp, pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from direct_measure.depth_carve import sample_surface  # noqa: E402
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.objio import load_obj  # noqa: E402

HALLUX_GAP_MM = 10.0
M1_MARGIN_MM = 5.0
N_BOOT = 10000


def Phi(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def phi(x):
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def clark_gap(mu_diff, theta):
    if theta <= 0:
        return 0.0
    a = abs(mu_diff) / theta
    return float(theta * (phi(a) - a * Phi(-a)))


def toe_extents(V, F, side):
    r = measure_foot(V, F, footedness=side, open_bottom='auto')
    ax = np.array(r['axis']['direction'], float)[:2]
    perp = np.array([-ax[1], ax[0]])
    ms = r['medial_sign']
    lm = r['landmarks']
    zc = float(r['qc']['floor_offset'])
    FL = float(r['FL'])
    toe2, ac, M1 = (np.array(lm[k], float) for k in ('toe2', 'acropodion', 'M1'))
    s = lambda P: P[..., :2] @ ax
    m = lambda P: ms * (P[..., :2] @ perp)
    s_ac = float(s(ac))
    front = (V[:, :2] @ ax) >= s_ac - 45.0
    P = sample_surface(V, F, 0.5, face_mask=front[F].any(1))
    P = P[(P[:, 2] - zc <= 0.4 * FL) & (s(P) >= s_ac - 45.0)]
    mp = m(P)
    win = (mp >= m(toe2) + HALLUX_GAP_MM) & (mp <= m(M1) + M1_MARGIN_MM)
    if not win.any():
        return None
    ih = np.flatnonzero(win)[np.argmax(s(P)[win])]
    hallux = P[ih]
    tflags = [f for f in r['qc'].get('flags', []) if f.startswith('toe2_')]
    which = 'hallux' if abs(m(ac) - m(hallux)) <= 8.0 else ('toe2' if abs(m(ac) - m(toe2)) <= 8.0 else 'other')
    return dict(X=float(s(hallux)), Y=float(s(toe2)), delta=float(s(hallux) - s(toe2)), m_sep=float(m(hallux) - m(toe2)), acropodion_toe=which, toe2_flags=tflags, FL=FL,
                hallux_over_FL=float((s(hallux) - s(ac) + FL) / FL), toe2_height=float(toe2[2] - zc), hallux_height=float(hallux[2] - zc))


def summarise(rows, rng):
    d = np.array([r['delta'] for r in rows])
    X = np.array([r['X'] for r in rows])
    Y = np.array([r['Y'] for r in rows])

    def stat(idx):
        dd = d[idx]
        th = dd.std(ddof=1)
        return dict(theta=th, mean=dd.mean(), clark=clark_gap(dd.mean(), th), empirical=np.maximum(X[idx], Y[idx]).mean() - max(X[idx].mean(), Y[idx].mean()))
    base = stat(np.arange(len(d)))
    bs = [stat(rng.integers(0, len(d), len(d))) for _ in range(N_BOOT)]
    ci = lambda k: [float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))]
    which = {k: int(sum(r['acropodion_toe'] == k for r in rows)) for k in ('hallux', 'toe2', 'other')}
    return dict(n=len(rows), mean_delta=float(base['mean']), mean_delta_ci95=ci('mean'), theta=float(base['theta']), theta_ci95=ci('theta'), alpha=float(base['mean'] / base['theta']),
                J_toe_clark=float(base['clark']), J_toe_clark_ci95=ci('clark'), J_toe_empirical=float(base['empirical']), J_toe_empirical_ci95=ci('empirical'),
                hallux_longer=int((d > 0).sum()), toe2_longer=int((d < 0).sum()), acropodion_belongs_to=which, delta_quartiles=[float(x) for x in np.percentile(d, [25, 50, 75])],
                flagged_toe2=int(sum(bool(r['toe2_flags']) for r in rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from uq_foot_prepare import read_ply_binary
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pops = {}
    rows = {}
    for sid in sorted(p.name for p in (data / 'Foot3D/Multiview').iterdir() if p.is_dir()):
        mp = data / 'Foot3D/Multiview' / sid / 'mesh.obj'
        if not mp.exists():
            continue
        V, F = load_obj(str(mp))
        r = toe_extents(V * 1000.0, F, None)
        if r:
            rows.setdefault('Foot3D truth (14)', {})[sid] = r
    manifest = json.loads((data / 'UQ_foot/manifest.json').read_text())
    for it in manifest:
        if it.get('loading') != 'fBW' or it.get('qc_ok') is False:
            continue
        sid = it['sid']
        V, F = read_ply_binary(str(data / 'UQ_foot/meshes' / it['mesh']))
        r = toe_extents(V, F, it.get('side', 'right'))
        if r:
            rows.setdefault('UQ standing, full body weight', {})[sid] = r
    res = {}
    for name, rr in list(rows.items()):
        clean = [r for r in rr.values() if not r['toe2_flags']]
        if len(clean) >= 5 and len(clean) < len(rr):
            rows[name + ', toe-2 landmark unflagged'] = {k: r for k, r in rr.items() if not r['toe2_flags']}
    for name, rr in rows.items():
        res[name] = summarise(list(rr.values()), rng)
        res[name]['per_foot'] = rr
    (out / 'j_c_toe_competition.json').write_text(json.dumps(res, indent=1))
    L = ['# J-c: competition of the hallux and the second toe for the front end', '', 'Delta = forward extent of the hallux - of the second toe along the axis (mm; > 0: hallux longer).  theta = SD(Delta).  Clark: J_toe = theta (phi(alpha) - |alpha| Phi(-|alpha|)).  '
         'Empirical: mean(max(X, Y)) - max(mean X, mean Y).  95 % percentile bootstrap over feet.', '',
         '| population | n | mean Delta | theta | alpha | J_toe Clark | J_toe empirical | hallux longer / toe 2 longer | acropodion belongs to hallux / toe 2 / other | toe2 flagged |', '|---|---|---|---|---|---|---|---|---|---|']
    for name, s in res.items():
        w = s['acropodion_belongs_to']
        L.append(f"| {name} | {s['n']} | {s['mean_delta']:+.2f} ({s['mean_delta_ci95'][0]:+.2f}..{s['mean_delta_ci95'][1]:+.2f}) | {s['theta']:.2f} ({s['theta_ci95'][0]:.2f}..{s['theta_ci95'][1]:.2f}) | {s['alpha']:+.2f} | "
                 f"{s['J_toe_clark']:.2f} ({s['J_toe_clark_ci95'][0]:.2f}..{s['J_toe_clark_ci95'][1]:.2f}) | {s['J_toe_empirical']:.2f} ({s['J_toe_empirical_ci95'][0]:.2f}..{s['J_toe_empirical_ci95'][1]:.2f}) | "
                 f"{s['hallux_longer']} / {s['toe2_longer']} | {w['hallux']} / {w['toe2']} / {w['other']} | {s['flagged_toe2']} |")
    (out / 'j_c_toe_competition.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
