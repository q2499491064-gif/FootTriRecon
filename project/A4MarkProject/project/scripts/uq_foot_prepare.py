"""UQ foot shape-function scans (Schuster et al., Proc R Soc B 2024; Zenodo 10360304 = Dryad 10.5061/dryad.g4f4qrfwt, CC0) -> the standing-domain training table of
the girth regression, the simplified meshes and the manifest.

The scans are ASCII PLY, mm, z up, sole cut at z = 0 (closed meshes: sole plane, the dorsum, a lower-leg stub capped at z = 125 mm), toe at +x, one foot per file
(`<id>_<mBW|fBW>_<R|Lr|L>.ply`: minimal / full body weight; R = right foot; Lr = left foot of a left-dominant person reflected about its length axis; L = the one
left foot (id 001) that was not reflected; it is reflected here, y -> -y with the face order reversed, so that every scan is a right foot).  Every scan is measured by the specification v2.4 (`measure_foot`; the footedness comes from the file name, the
geometry-only inference is stored next to it as a check) and cut on the four measuring planes of the B4 height measurement exactly as `girth_meshes_prepare.py`
does for the Foot3D Meshes, so `truth.json` has the schema of `meshes_truth.json` (`scans[*]` with FL, FW, IH, BH, H_D, planes{IG, D, BG, IG_GB}) plus `hw` (heel width)
and the mesh checks.  The raw PLYs are not kept: `--faces` quadric-decimated binary PLYs are written to `--out/meshes`, and the planes of the full scan are cut again
on the decimated mesh (`simplify_check.json`) so the loss of the decimation is on record.

    python scripts/uq_foot_prepare.py --raw <dir of *.ply> --out <dir> [--faces 12000] [--workers 2]
"""
import argparse
import glob
import hashlib
import json
import os
import re
import struct
import sys
import traceback
from multiprocessing import Pool

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from measurement.foot_measure import measure_foot  # noqa: E402
from measurement.section_truth import PLANES, heel_truth, plane_truths  # noqa: E402

NAME = re.compile(r'^(\d+)_(mBW|fBW)_(R|Lr|L)\.ply$')
# `measure_foot` flags that make the stations of a scan unreliable (axis iteration, side by geometry); the other flags only describe the toe-2 / window search
BLOCKING_FLAGS = ('axis_not_converged', 'axis_oscillation', 'medial_check_conflict')


def qc_ok(rec):
    """True when no blocking flag is set, the side by geometry equals the side by file name and the planes were measured."""
    return not (set(rec['flags']) & set(BLOCKING_FLAGS)) and rec['side_inferred'] == rec['side_from_name'] and all(rec['planes'][n].get('G') for n in PLANES)


def read_ply_ascii(path):
    with open(path, 'rb') as f:
        hdr = []
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            hdr.append(line)
            if line == 'end_header':
                break
        assert hdr[1].startswith('format ascii'), hdr[1]
        nv = int([h for h in hdr if h.startswith('element vertex')][0].split()[-1])
        nf = int([h for h in hdr if h.startswith('element face')][0].split()[-1])
        V = np.loadtxt(f, max_rows=nv)
        T = np.loadtxt(f, max_rows=nf, dtype=int)
    assert (T[:, 0] == 3).all(), 'not a triangle mesh'
    return V[:, :3].copy(), T[:, 1:4].copy()


def write_ply_binary(path, V, F):
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\ncomment simplified from the UQ foot scan (see derived/uq_foot/README.md)\n'
                + f'element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n'.encode())
        f.write(np.asarray(V, '<f4').tobytes())
        rec = np.zeros(len(F), dtype=[('n', 'u1'), ('i', '<i4', 3)])
        rec['n'] = 3
        rec['i'] = F
        f.write(rec.tobytes())


def read_ply_binary(path):
    with open(path, 'rb') as f:
        hdr = []
        while True:
            line = f.readline().decode('ascii').strip()
            hdr.append(line)
            if line == 'end_header':
                break
        nv = int([h for h in hdr if h.startswith('element vertex')][0].split()[-1])
        nf = int([h for h in hdr if h.startswith('element face')][0].split()[-1])
        V = np.frombuffer(f.read(nv * 12), '<f4').reshape(nv, 3).astype(float)
        rec = np.frombuffer(f.read(nf * 13), dtype=[('n', 'u1'), ('i', '<i4', 3)])
    return V, rec['i'].astype(int)


def mesh_checks(V, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nv = len(V)
    r = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    c = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    ncomp = int(connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(nv, nv)), directed=False)[0])
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1)
    _, cnt = np.unique(e[:, 0].astype(np.int64) * nv + e[:, 1], return_counts=True)
    vol = float(np.einsum('ij,ij->i', V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)
    return dict(n_components=ncomp, n_boundary_edges=int((cnt == 1).sum()), n_nonmanifold_edges=int((cnt > 2).sum()), signed_volume_cm3=vol / 1000.0,
                bbox_min=V.min(0).round(2).tolist(), bbox_max=V.max(0).round(2).tolist())


def planes_record(V, F, m):
    tr = plane_truths(V, F, m)
    return {n: tr[n] for n in PLANES}, float(tr['H_D'])


def run_scan(args):
    fn, raw, faces, out_meshes = args
    mt = NAME.match(os.path.basename(fn))
    pid, loading, kind = mt.group(1), mt.group(2), mt.group(3)
    try:
        V, F = read_ply_ascii(fn)
        md5 = hashlib.md5(open(fn, 'rb').read()).hexdigest()
        checks = mesh_checks(V, F)
        side_name = 'right'
        if kind == 'L':                                                            # the one unreflected left foot: reflect it like the 'Lr' files of the set
            V = V * np.array([1.0, -1.0, 1.0])
            F = F[:, ::-1].copy()
            checks['reflected_by_us'] = True
        m0 = measure_foot(V, F, footedness=side_name)
        z_c = float(m0['qc']['floor_offset'])
        V = V.copy()
        V[:, 2] -= z_c                                                             # the sole at z = 0 (|z_c| <= 0.1 mm for all scans of the set)
        m = measure_foot(V, F, footedness=side_name)
        m_free = measure_foot(V, F, footedness=None)                               # geometry-only side: a check of the file-name convention
        rec = dict(sid=f'{pid}_{loading}', pid=pid, loading=loading, file=os.path.basename(fn), md5=md5, kind=kind,
                   side='right' if m['medial_sign'] > 0 else 'left', side_inferred='right' if m_free['medial_sign'] > 0 else 'left', side_from_name=side_name,
                   FL=m['FL'], FW=m['FW'], BW=m['BW'], IH=m['IH'], BH=m['BH'], H_D=float(m['landmarks']['tarsal_top'][2]), z_c_before=z_c, z_c_after=float(m['qc']['floor_offset']),
                   flags=m['qc']['flags'], mesh=checks)
        rec['planes'], rec['H_D'] = planes_record(V, F, m)
        try:
            rec['hw'] = heel_truth(V, F, m)
        except Exception:                                                          # noqa: BLE001
            rec['hw'] = None
        # decimated mesh and its loss
        import fast_simplification
        Vs, Fs = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=faces, agg=7)
        Vs = Vs.astype(float)
        out = os.path.join(out_meshes, f'{pid}_{loading}.ply')
        write_ply_binary(out, Vs, Fs)
        Vr, Fr = read_ply_binary(out)                                              # what the repository will hold
        trs, _ = planes_record(Vr, Fr, m)
        loss = {n: {k: trs[n][k] - rec['planes'][n][k] for k in ('W', 'H', 'G')} for n in PLANES}
        rec['qc_ok'] = bool(qc_ok(rec))
        rec['simplified'] = dict(file=f'{pid}_{loading}.ply', sha256=hashlib.sha256(open(out, 'rb').read()).hexdigest(), n_vertices=int(len(Vr)), n_faces=int(len(Fr)),
                                 bytes=os.path.getsize(out), loss=loss, checks=mesh_checks(Vr, Fr))
        return rec
    except Exception:                                                              # noqa: BLE001
        return dict(sid=f'{pid}_{loading}', file=os.path.basename(fn), error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--faces', type=int, default=12000)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--only', nargs='*', default=None, help='file names (subset, for tests)')
    a = ap.parse_args()
    out_meshes = os.path.join(a.out, 'meshes')
    os.makedirs(out_meshes, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.raw, '*.ply')))
    files = [f for f in files if NAME.match(os.path.basename(f))]
    if a.only:
        files = [f for f in files if os.path.basename(f) in a.only]
    with Pool(a.workers) as pool:
        recs = pool.map(run_scan, [(f, a.raw, a.faces, out_meshes) for f in files], chunksize=2)
    bad = [r for r in recs if 'error' in r]
    recs = [r for r in recs if 'error' not in r]
    if a.only and os.path.exists(os.path.join(a.out, 'truth.json')):                # a partial rerun replaces its scans in the existing table
        old = json.load(open(os.path.join(a.out, 'truth.json')))['scans']
        keep = [r for r in old if r['sid'] not in {x['sid'] for x in recs}]
        recs = keep + recs
    recs = sorted(recs, key=lambda r: r['sid'])
    json.dump(dict(scans=recs, errors=bad, source=dict(zenodo='10.5281/zenodo.10360304', dryad='10.5061/dryad.g4f4qrfwt', license='CC0 1.0', faces=a.faces)),
              open(os.path.join(a.out, 'truth.json'), 'w'), indent=1)
    man = [dict(sid=r['sid'], pid=r['pid'], loading=r['loading'], source_file=r['file'], source_md5=r['md5'], kind=r['kind'], side=r['side'], mesh=r['simplified']['file'],
                mesh_sha256=r['simplified']['sha256'], n_faces=r['simplified']['n_faces'], bytes=r['simplified']['bytes'], qc_ok=r['qc_ok'],
                qc_flags=[f for f in r['flags'] if f in BLOCKING_FLAGS or f in ('fragment_removed', 'hph_band_open', 'm1_window_edge') or f.startswith('leg_component')]) for r in recs]
    json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print(len(recs), 'scans,', len(bad), 'errors')
    for r in bad:
        print(r['sid'], r['error'].splitlines()[-1])


if __name__ == '__main__':
    main()
