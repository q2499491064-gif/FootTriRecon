"""Write a fake `<P>/foot3d_mv/<sid>/mesh.obj` tree (metres, open sole, leg cut at 150 mm) from synthetic feet.

Lets anything written for the Foot3D Multiview layout (run_foot3d.py, the C4 generator, B4 code) be
exercised on CPU before the real scans are available. Scale 0.92..1.08, odd scenes mirrored (right feet).
With --fits, also writes `<P>/paper_fits/<METHOD>/<sid>/mesh.obj` (closed sole, smooth random displacement
+ small scale/pose error) so run_c3_eval.py can be exercised end to end. The fits are fake: the numbers they
produce say nothing about FOUND/FOCUS.
Usage (from the code root): python scripts/make_fake_foot3d_mv.py <P> [--n 14] [--fits]
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from measurement.synthetic_foot import make_foot, mirror_y, write_obj  # noqa: E402


FIT_AMPLITUDE_MM = {'FOUND': 1.5, 'FOCUS_O': 1.0, 'FOCUS_SFM': 1.2, 'COLMAP': 3.0}


def perturb(V, rng, amp):
    """Smooth displacement (three sinusoids per axis), 0.4 % scale error, 1 mm / 0.5 degree pose error."""
    d = np.zeros_like(V)
    for ax in range(3):
        for _ in range(3):
            k = rng.normal(0, 1 / 60.0, 3)
            d[:, ax] += amp / 3 * np.sin(V @ k * 2 * np.pi + rng.uniform(0, 2 * np.pi))
    scale = 1 + rng.normal(0, 0.004)
    a = np.radians(rng.normal(0, 0.5))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return (V * scale + d) @ R.T + np.array([*rng.normal(0, 1.0, 2), 0.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=14)
    ap.add_argument('--fits', action='store_true')
    a = ap.parse_args()
    V0, F0 = make_foot(1.0, closed=False)
    keep = V0[F0][:, :, 2].max(1) <= 150.0  # open leg cut like the scans
    F0 = F0[keep]
    Vc0, Fc0 = make_foot(1.0, closed=True)
    Fc0 = Fc0[Vc0[Fc0][:, :, 2].max(1) <= 150.0]
    rng = np.random.default_rng(0)
    for k in range(a.n):
        sid = f'{35 + k:04d}'
        s = np.linspace(0.92, 1.08, a.n)[k]
        V, F = V0 * s, F0
        if k % 2:
            V, F = mirror_y(V, F)
        d = os.path.join(a.out, 'foot3d_mv', sid)
        os.makedirs(d, exist_ok=True)
        write_obj(os.path.join(d, 'mesh.obj'), V / 1000.0, F)
        if a.fits:
            for meth, amp in FIT_AMPLITUDE_MM.items():
                Vf, Ff = Vc0 * s, Fc0
                if k % 2:
                    Vf, Ff = mirror_y(Vf, Ff)
                dm = os.path.join(a.out, 'paper_fits', meth, sid)
                os.makedirs(dm, exist_ok=True)
                write_obj(os.path.join(dm, 'mesh.obj'), perturb(Vf, rng, amp) / 1000.0, Ff)
        print(sid, f'scale {s:.3f}', 'right' if k % 2 else 'left')


if __name__ == '__main__':
    main()
