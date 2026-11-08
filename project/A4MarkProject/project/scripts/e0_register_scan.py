"""Registered scan -> OBJ in the world frame of the B4 cameras (mm), the input of `e0_observability.py generic`.

The recipe is the one of `pair_edge_bias.py` (data repo `derived/p1scan_scan_side/edge_bias/`): the ring-mode scan (`process_scan(..., mode='ring')`), the sheet registration (R, t) of the
scan from `registration/<group>.json`, then ring -> S1 (Y up) -> B4 world (A4 centre, y to the paper top):  xy' = xy R^T + t;  x' -= 105;  y' += 148.5.  z is kept (the sheet is z = 0).
Not run in the cloud (the scans are local only): check one result by overlaying its silhouette on a mask, or by comparing with `pair_edge_bias.py`'s overlay of the same pair.

    python scripts/e0_register_scan.py --scan <scan.obj> --side L|R --registration <registration/<group>.json> --out <registered.obj>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement.scan_reference import process_scan  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scan', required=True)
    ap.add_argument('--side', required=True, choices=['L', 'R'])
    ap.add_argument('--registration', required=True, help='registration/<group>.json of the scan-side folder of the subject')
    ap.add_argument('--out', required=True)
    ap.add_argument('--x-offset', type=float, default=-105.0)
    ap.add_argument('--y-offset', type=float, default=148.5)
    a = ap.parse_args()
    row = next(s for s in json.loads(Path(a.registration).read_text())['scans'] if s['file'] == Path(a.scan).name)
    reg = row.get('registration') or {}
    if not reg.get('ok', True) or 'R' not in reg:
        raise SystemExit(f"no usable registration for {Path(a.scan).name}: {reg.get('reasons') or row.get('reason')}")
    Vc, Fc = process_scan(a.scan, a.side, mode='ring')['mesh']
    R2, t2 = np.array(reg['R'], float), np.array(reg['t'], float)
    Vw = np.array(Vc, float)
    Vw[:, :2] = Vw[:, :2] @ R2.T + t2
    Vw[:, 0] += a.x_offset
    Vw[:, 1] += a.y_offset
    with open(a.out, 'w') as f:
        f.writelines(f'v {x:.4f} {y:.4f} {z:.4f}\n' for x, y, z in Vw)
        f.writelines(f'f {i + 1} {j + 1} {k + 1}\n' for i, j, k in np.asarray(Fc, int))
    print(a.out, len(Vw), 'vertices', len(Fc), 'faces')


if __name__ == '__main__':
    main()
