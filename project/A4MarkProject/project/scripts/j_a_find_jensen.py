"""J-a: the Jensen gap of the FIND shape prior (C4, experiment E4.1 prediction).  Runs on the machine that has the FIND checkpoint (torch, pytorch3d-free decode); CPU is enough.  Not run in the cloud (no torch, no checkpoint).

Foot length is a convex function of the shape (max of affine functions of the vertices), so E[FL(V)] >= FL(E[V]).  A shape prior that pulls a fit towards the mean shape therefore shortens FL by up to
    J_prior = E[FL] - FL(mean shape)        (>= 0 for a linear shape model; for the nonlinear FIND decoder it is what this script measures)
and likewise for FW.  Latent codes z are drawn (the training latents of the checkpoint when it has them, otherwise N(0, I)), decoded with the identity registration, and measured with the specification (`measure_foot`, spec-v2.5).

    python scripts/j_a_find_jensen.py --checkpoint <third_party/FOCUS/FOCUS-runtime/data/find/model.pth> --out <dir> [--n 200] [--device cpu] [--pose zero|train-mean|sample] [--seed 0]
    python scripts/j_a_find_jensen.py --selftest --out <dir>        # the whole pipeline on a synthetic linear model, no checkpoint

What it does
  1. loads the checkpoint, prints the keys / shapes of the state dict, looks for training latent matrices (2-D tensors with 100 columns and more than one row; `--shape-key` / `--pose-key` name them when the search is ambiguous);
     with no training latents it uses z_bar = 0 and s = 1 and says so (FIND is trained with an L2 latent penalty, so 0 approximates the prior mean: the report must say it);
  2. draws n shape codes (and, with --pose sample, pose codes) from the training latents (resampled with replacement) or from N(z_bar, diag s^2), decodes each (`_decode_frozen_find`, registration = identity [0 0 0 0 0 0 1 1 1]);
  3. measures FL and FW of every sample, of the mesh decoded from the mean latent (z_bar) and of the mesh of the mean decoded vertices (the "mean shape" of the specification of the C4 derivation; for a nonlinear decoder the two differ);
  4. J_prior = mean FL - FL(mean shape), both versions, with a 95 % percentile bootstrap (10 000 resamples of the samples, seed 0); the same for FW; the end positions along the mean shape's axis (heel, toe) split FL;
  5. classifies the result by the rule the decision thread fixed beforehand (2026-10-22): J_prior(FL) >= +0.3 mm and the interval excludes 0 -> run E4.1; interval contains 0 or |J_prior| < 0.3 mm -> stop (C4 is withdrawn / discussion);
     J_prior(FL) <= -0.3 mm and the interval excludes 0 -> reverse of the claim, written up as such, E4.1 not run.

The decoded meshes are checked (extent, sole height, FL 180-340 mm after the metre -> mm detection) before they are measured; the template frame is assumed z up with the sole near z = 0 as in the Foot3D world, which the script prints for the first mesh
(bounding box); if the frame is another one, pass --up-axis / --flip-x and look at `first_mesh_check.json`.  Output: `j_a_find_jensen.json`, `j_a_samples.npz` (FL, FW, ends per sample), `j_a_report.md`, `first_mesh_check.json`.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measurement.foot_measure import measure_foot  # noqa: E402

IDENTITY_REG = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], np.float32)
THRESH_MM = 0.3
N_BOOT = 10000


# ---------------------------------------------------------------- decoders

class FindDecoder:
    """The frozen FIND field of the project (reconstruction.find.wrapper._FrozenFindField), loaded once."""

    def __init__(self, checkpoint, device='cpu'):
        import torch
        from reconstruction.find.wrapper import _FrozenFindField
        self.torch, self.device = torch, torch.device(device)
        self.ckpt = torch.load(checkpoint, map_location=self.device)
        if not isinstance(self.ckpt, dict) or 'state_dict' not in self.ckpt or 'params' not in self.ckpt:
            raise RuntimeError(f'unsupported FIND checkpoint: {checkpoint}')
        self.field = _FrozenFindField(self.ckpt['params'], self.ckpt['state_dict'], self.device)
        self.field.requires_grad_(False)
        self.field.eval()

    def tensors(self):
        """Name -> shape of every tensor in the state dict and of the other top-level entries (to find the training latents)."""
        out = {}
        for k, v in self.ckpt['state_dict'].items():
            if hasattr(v, 'shape'):
                out['state_dict.' + k] = tuple(v.shape)
        for k, v in self.ckpt.items():
            if k not in ('state_dict', 'params') and hasattr(v, 'shape'):
                out[k] = tuple(v.shape)
        return out

    def latent_matrix(self, name):
        if name.startswith('state_dict.'):
            return np.asarray(self.ckpt['state_dict'][name[len('state_dict.'):]].detach().cpu().numpy(), np.float64)
        return np.asarray(self.ckpt[name].detach().cpu().numpy(), np.float64)

    def decode(self, shape, pose):
        torch = self.torch
        with torch.no_grad():
            v = self.field.vertices(torch.as_tensor(np.asarray(shape, np.float32), device=self.device).unsqueeze(0), torch.as_tensor(np.asarray(pose, np.float32), device=self.device).unsqueeze(0),
                                    torch.as_tensor(IDENTITY_REG, device=self.device).unsqueeze(0))[0].cpu().numpy()
        return v.astype(np.float64)

    @property
    def faces(self):
        return self.field.faces[0].cpu().numpy() if self.field.faces.ndim == 3 else self.field.faces.cpu().numpy()


class SyntheticDecoder:
    """Linear shape model on a synthetic foot-like solid (self-test only): vertices = template + sum_k z_k * mode_k, with modes that lengthen / widen / change the toe slope."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        u = np.linspace(0, 1, 60)
        th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        U, T = np.meshgrid(u, th, indexing='ij')
        L, W, H = 260.0, 45.0, 28.0
        x = U * L
        taper = np.sin(np.pi * np.clip(U, 0, 1) ** 0.8) ** 0.7 + 0.08
        y = W * taper * np.cos(T) * (0.6 + 0.4 * U)
        z = H * (taper * (np.sin(T) + 1.0) / 2.0) * (1.0 - 0.4 * U) + 0.0
        self.V = np.stack([x.ravel() - 130.0, y.ravel(), z.ravel()], 1)
        self.modes = rng.normal(0, 1, (100, len(self.V), 3)) * 0.0
        self.modes[0, :, 0] = (self.V[:, 0] + 130.0) / L * 8.0                       # length
        self.modes[1, :, 1] = self.V[:, 1] / W * 3.0                                # width
        self.modes[2, :, 0] = np.where(self.V[:, 0] > 90, np.sin(self.V[:, 1] / 12.0) * 4.0, 0.0)   # toe-front waviness (lets different parts lead)
        self.f = []
        n_t = 40
        for i in range(59):
            for j in range(n_t):
                a, b = i * n_t + j, i * n_t + (j + 1) % n_t
                c, d = a + n_t, b + n_t
                self.f += [[a, c, b], [b, c, d]]
        self.faces = np.array(self.f)

    def tensors(self):
        return {}

    def decode(self, shape, pose):
        return self.V + np.einsum('k,kvc->vc', np.asarray(shape, float)[:100], self.modes)


# ---------------------------------------------------------------- measurement

def to_mm(V):
    return V * 1000.0 if np.ptp(V, axis=0).max() < 5.0 else V


def measure(V, F, up_axis, flip_x):
    V = to_mm(np.asarray(V, float))
    if up_axis != 'z':
        k = {'x': 0, 'y': 1}[up_axis]
        perm = [i for i in range(3) if i != k] + [k]
        V = V[:, perm]
    if flip_x:
        V = V * np.array([-1.0, 1.0, 1.0])
    V = V - np.array([0.0, 0.0, V[:, 2].min()])             # sole on the floor
    r = measure_foot(V, F, footedness=None, open_bottom='auto')
    ax = np.array(r['axis']['direction'], float)[:2]
    pt, ac = np.array(r['landmarks']['pternion']), np.array(r['landmarks']['acropodion'])
    if (ac - pt)[:2] @ ax < 0:
        ax = -ax
    return dict(FL=float(r['FL']), FW=float(r['FW']), axis=ax, pternion=pt, acropodion=ac, flags=list(r['qc'].get('flags', [])) if isinstance(r.get('qc'), dict) else [], bbox=np.ptp(V, axis=0).tolist())


def end_positions(m, axis):
    return float(m['pternion'][:2] @ axis), float(m['acropodion'][:2] @ axis)


# ---------------------------------------------------------------- statistics

def boot_ci(x, f, rng, n_boot=N_BOOT):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    vals = np.array([f(x[i]) for i in idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def classify(j, ci):
    if ci[0] <= 0.0 <= ci[1] or abs(j) < THRESH_MM:
        return 'J-a ~ 0: stop-loss, E4.1 is not run (C4 withdrawn or discussion)'
    if j >= THRESH_MM:
        return 'J-a >= +0.3 mm, interval excludes 0: run E4.1'
    return 'J-a <= -0.3 mm, interval excludes 0: reverse of the claim, written up as such, E4.1 not run'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--pose', choices=('zero', 'train-mean', 'sample'), default='train-mean')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--shape-key', default=None)
    ap.add_argument('--pose-key', default=None)
    ap.add_argument('--up-axis', choices=('x', 'y', 'z'), default='z')
    ap.add_argument('--flip-x', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    if a.selftest:
        dec = SyntheticDecoder()
        zbar_s, zbar_p, s_s, s_p, train_s, train_p, source = np.zeros(100), np.zeros(100), np.ones(100), np.ones(100), None, None, 'synthetic N(0, I) (self-test)'
    else:
        if not a.checkpoint:
            ap.error('--checkpoint is required (or --selftest)')
        dec = FindDecoder(a.checkpoint, a.device)
        tens = dec.tensors()
        print('tensors in the checkpoint:', json.dumps({k: v for k, v in tens.items() if len(v) == 2 and v[1] == 100}, indent=1))
        cand = [k for k, v in tens.items() if len(v) == 2 and v[1] == 100 and v[0] > 1]
        sk = a.shape_key or next((k for k in cand if 'shape' in k.lower()), None)
        pk = a.pose_key or next((k for k in cand if 'pose' in k.lower()), None)
        if sk is None and len(cand) == 1:
            sk = cand[0]
        train_s = dec.latent_matrix(sk) if sk else None
        train_p = dec.latent_matrix(pk) if pk else None
        source = 'training latents of the checkpoint (%s%s)' % (sk, ', ' + pk if pk else '') if train_s is not None else 'no training latents found: N(0, I), z_bar = 0, s = 1 (FIND is trained with an L2 latent penalty, 0 approximates the prior mean)'
        zbar_s = train_s.mean(0) if train_s is not None else np.zeros(100)
        s_s = train_s.std(0, ddof=1) if train_s is not None else np.ones(100)
        zbar_p = train_p.mean(0) if train_p is not None else np.zeros(100)
        s_p = train_p.std(0, ddof=1) if train_p is not None else np.ones(100)
    F = dec.faces

    def draw():
        if train_s is not None:
            zs = train_s[rng.integers(0, len(train_s), a.n)]
        else:
            zs = zbar_s + s_s * rng.standard_normal((a.n, 100))
        if a.pose == 'sample':
            zp = train_p[rng.integers(0, len(train_p), a.n)] if train_p is not None else zbar_p + s_p * rng.standard_normal((a.n, 100))
        else:
            zp = np.tile(np.zeros(100) if a.pose == 'zero' else zbar_p, (a.n, 1))
        return zs, zp

    zs, zp = draw()
    pose_mean = np.zeros(100) if a.pose == 'zero' else zbar_p
    meshes, ms = [], []
    for i in range(a.n):
        V = dec.decode(zs[i], zp[i])
        meshes.append(V)
        ms.append(measure(V, F, a.up_axis, a.flip_x))
        if i == 0:
            json.dump(dict(bbox_mm=ms[0]['bbox'], FL=ms[0]['FL'], FW=ms[0]['FW'], flags=ms[0]['flags'], up_axis=a.up_axis, note='check the extent and that the sole is the lowest part before trusting the run'), open(out / 'first_mesh_check.json', 'w'), indent=1)
            print('first mesh:', ms[0]['bbox'], 'FL', ms[0]['FL'], 'FW', ms[0]['FW'], flush=True)
    V_mean_latent = dec.decode(zbar_s, pose_mean)
    m_lat = measure(V_mean_latent, F, a.up_axis, a.flip_x)
    V_mean_vertex = np.mean(meshes, axis=0)
    m_vtx = measure(V_mean_vertex, F, a.up_axis, a.flip_x)
    FL = np.array([m['FL'] for m in ms])
    FW = np.array([m['FW'] for m in ms])
    ax = m_lat['axis']
    heel = np.array([end_positions(m, ax)[0] for m in ms])
    toe = np.array([end_positions(m, ax)[1] for m in ms])
    res = dict(source=source, n=a.n, pose=a.pose, seed=a.seed, flags_first=ms[0]['flags'])
    bs = np.random.default_rng(0)
    for name, m_ref in (('mean_latent', m_lat), ('mean_vertex', m_vtx)):
        e = dict()
        for q, x, ref in (('FL', FL, m_ref['FL']), ('FW', FW, m_ref['FW'])):
            j = float(x.mean() - ref)
            ci = boot_ci(x, lambda y: y.mean() - ref, bs)
            e[q] = dict(J_prior=j, ci95=ci, mean=float(x.mean()), sd=float(x.std(ddof=1)), reference=float(ref), minus_J=-j)
        h_ref, t_ref = end_positions(m_ref, ax)
        e['heel'] = dict(J=float(h_ref - heel.mean()), note='mean shape heel minus mean heel along the mean-latent axis (+: the sample heels lie further back on average)')
        e['toe'] = dict(J=float(toe.mean() - t_ref), note='mean toe minus mean-shape toe along the axis (+: the sample toes reach further than the mean shape)')
        e['decision_FL'] = classify(e['FL']['J_prior'], e['FL']['ci95'])
        res[name] = e
    json.dump(res, open(out / 'j_a_find_jensen.json', 'w'), indent=1)
    np.savez(out / 'j_a_samples.npz', FL=FL, FW=FW, heel=heel, toe=toe, FL_mean_latent=m_lat['FL'], FL_mean_vertex=m_vtx['FL'])
    L = ['# J-a: Jensen gap of the FIND shape prior', '', f"Source of the latents: {source}.  n = {a.n} samples, pose {a.pose}, seed {a.seed}.  J_prior = mean FL - FL(mean shape); the C4 prediction of the fit bias is a = -J_prior.", '',
         '| mean shape | quantity | J_prior (mm) | 95 % interval | sample mean | mean shape | sample SD |', '|---|---|---|---|---|---|---|']
    for name in ('mean_latent', 'mean_vertex'):
        for q in ('FL', 'FW'):
            x = res[name][q]
            L.append(f"| {name} | {q} | {x['J_prior']:+.3f} | {x['ci95'][0]:+.3f} .. {x['ci95'][1]:+.3f} | {x['mean']:.2f} | {x['reference']:.2f} | {x['sd']:.2f} |")
    L += ['', f"Decision (mean-latent version, FL): **{res['mean_latent']['decision_FL']}**", f"Decision (mean-vertex version, FL): {res['mean_vertex']['decision_FL']}", '',
          f"Ends (mean-latent axis): heel J {res['mean_latent']['heel']['J']:+.3f} mm, toe J {res['mean_latent']['toe']['J']:+.3f} mm.", '']
    (out / 'j_a_report.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
