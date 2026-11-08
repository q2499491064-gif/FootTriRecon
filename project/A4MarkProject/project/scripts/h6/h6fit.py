"""Frozen FIND fit of one target (canonical frame). python3 h6fit.py <dataset> <name> <mesh_path> <side|auto> <unit_scale> <out_json>"""
import sys, json, time, numpy as np, torch
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from h6lib import *
from scipy.spatial import cKDTree

torch.set_num_threads(int(__import__('os').environ.get('H6_THREADS', '1')))
LAM = 0.05
_FD = None


def fd():
    global _FD
    if _FD is None:
        f = Find()
        v = f.tv.numpy() * 1000
        zmin = v[:, 2].min()
        v[:, 2] -= zmin
        T, info = canonical(v, f.tf.numpy())
        F = fix_faces(f.tf.numpy(), T)
        vc = apply(T, v)
        nrm = vertex_normals(vc, F)
        f.T = T; f.zmin = zmin; f.Fc = F; f.tinfo = info
        f.Tt = torch.tensor(T, dtype=torch.float32)
        f.eligible = np.where(nrm[:, 2] > NZ_PLANTAR)[0]
        _FD = f
    return _FD


def to_canon(f, Vn):          # FIND native (m) -> template canonical (mm), torch
    p = Vn * 1000.0 - torch.tensor([0, 0, f.zmin], dtype=torch.float32)
    return p @ f.Tt[:3, :3] + f.Tt[3, :3]


def pose_q(Q, rot, t, s):
    return (Q * s) @ euler_xyz(rot) + t


def target_points(Vc, Fc, n=12000):
    P, N = area_sample(Vc, Fc, n, seed=1)
    k = (P[:, 2] >= ZLO) & (P[:, 2] <= HC) & (N[:, 2] > NZ_PLANTAR)
    return P[k], N[k]


def simple_sizes(P):
    lo = P[P[:, 2] < 50.0]
    x0, x1 = lo[:, 0].min(), lo[:, 0].max()
    L = x1 - x0
    u = (lo[:, 0] - x0) / L
    fw = np.ptp(lo[(u > 0.5) & (u < 0.9), 1])
    def h_at(c):
        uu = (P[:, 0] - x0) / L
        s = P[(uu > c - 0.03) & (uu < c + 0.03)]
        return float(s[:, 2].max()) if len(s) else np.nan
    return dict(x0=float(x0), x1=float(x1), FL=float(L), FW=float(fw), H50=h_at(0.5), H90=h_at(0.9), H70=h_at(0.7))


def fit(Vc, Fc, iters_a=100, iters_b=300, seed=0, log=None):
    f = fd()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P, N = target_points(Vc, Fc)
    Pt = torch.tensor(P, dtype=torch.float32)
    st = simple_sizes(P)
    with torch.no_grad():
        Q0 = to_canon(f, f.verts(torch.zeros(1, 100), torch.zeros(1, 100), torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1.0])))
    sq = simple_sizes(Q0.numpy()[f.eligible])
    shape = torch.zeros(1, 100, requires_grad=True)
    pose = torch.zeros(1, 100, requires_grad=True)
    rot = torch.zeros(3, requires_grad=True)
    t = torch.tensor([st['x0'] - sq['x0'] * st['FL'] / sq['FL'], 0.0, 0.0], requires_grad=True)
    s = torch.tensor([st['FL'] / sq['FL'], st['FW'] / sq['FW'], st['FL'] / sq['FL']], requires_grad=True)
    reg0 = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1.0])
    elig = torch.tensor(f.eligible)

    def loss_fn(nsub=4000):
        idx = elig[torch.tensor(rng.choice(len(elig), nsub, replace=False))]
        Q = to_canon(f, f.verts(shape, pose, reg0, idx))
        Q = pose_q(Q, rot, t, s)
        keep = (Q[:, 2] >= ZLO) & (Q[:, 2] <= HC)
        Q = Q[keep]
        ti = torch.tensor(rng.choice(len(Pt), min(6000, len(Pt)), replace=False))
        D = torch.cdist(Pt[ti], Q)
        cd = D.min(1).values.mean() + D.min(0).values.mean()
        return cd + LAM * (shape.square().sum() + pose.square().sum()), cd

    opt = torch.optim.Adam([dict(params=[rot], lr=0.01), dict(params=[t], lr=0.5), dict(params=[s], lr=0.005)])
    for i in range(iters_a):
        opt.zero_grad(); l, cd = loss_fn(); l.backward(); opt.step()
    opt = torch.optim.Adam([dict(params=[shape, pose], lr=0.02), dict(params=[rot], lr=0.005), dict(params=[t], lr=0.25), dict(params=[s], lr=0.002)])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters_b)
    for i in range(iters_b):
        opt.zero_grad(); l, cd = loss_fn(); l.backward(); opt.step(); sch.step()
        if log and i % 150 == 0:
            log(f'  it {i} cd {cd.item():.3f}')
    with torch.no_grad():
        Q = pose_q(to_canon(f, f.verts(shape, pose, reg0)), rot, t, s).numpy()
    return Q, dict(shape=shape.detach().numpy()[0].tolist(), pose=pose.detach().numpy()[0].tolist(), rot=rot.detach().numpy().tolist(), t=t.detach().numpy().tolist(), s=s.detach().numpy().tolist())


REGIONS = dict(heel=(0, 0.15), mid=(0.15, 0.5), fore=(0.5, 0.8), toe=(0.8, 1.01))


def evaluate(Vc, Fc, Q):
    f = fd()
    P, N = target_points(Vc, Fc, 30000)
    Pp, Np = area_sample(Q, f.Fc, 150000, seed=2)
    k = (Pp[:, 2] >= ZLO) & (Pp[:, 2] <= HC) & (Np[:, 2] > NZ_PLANTAR)
    Pp, Np = Pp[k], Np[k]
    tr = cKDTree(Pp)
    d, j = tr.query(P)
    sgn = np.einsum('ij,ij->i', P - Pp[j], Np[j])          # >0: the scan lies outside the model (model too small there)
    d2, _ = cKDTree(P).query(Pp)
    st, sp = simple_sizes(P), simple_sizes(Pp)
    u = (P[:, 0] - st['x0']) / st['FL']
    out = dict(t2p_mean=float(d.mean()), t2p_p95=float(np.percentile(d, 95)), p2t_mean=float(d2.mean()), chamfer=float(d.mean() + d2.mean()),
               signed_mean=float(sgn.mean()), sizes_target=st, sizes_fit=sp,
               dFL=sp['FL'] - st['FL'], dFW=sp['FW'] - st['FW'], heel_d=sp['x0'] - st['x0'], toe_d=sp['x1'] - st['x1'],
               dH50=sp['H50'] - st['H50'], dH70=sp['H70'] - st['H70'], dH90=sp['H90'] - st['H90'], regions={})
    for r, (a, b) in REGIONS.items():
        for part, m in (('all', np.ones(len(P), bool)), ('dorsum', N[:, 2] > 0.5), ('side', N[:, 2] <= 0.5)):
            sel = (u >= a) & (u < b) & m
            if sel.sum() > 30:
                out['regions'][f'{r}_{part}'] = dict(n=int(sel.sum()), absd=float(d[sel].mean()), signed=float(sgn[sel].mean()))
    return out


def load_mesh(path, scale):
    import trimesh
    if path.endswith('.npz'):
        z = np.load(path)
        return z['V'].astype(float) * scale, z['F'].astype(int)
    m = trimesh.load(path, force='mesh', process=False)
    return np.asarray(m.vertices, float) * scale, np.asarray(m.faces, int)


def run_one(dataset, name, path, side, scale, out_json, save_mesh=None):
    t0 = time.time()
    V, F = load_mesh(path, scale)
    if V[:, 2].min() < -5 or V[:, 2].min() > 5:
        raise ValueError(f'{name}: floor not at z=0 ({V[:, 2].min():.1f})')
    T, info = canonical(V, F, side=side)
    Vc, Fc = apply(T, V), fix_faces(F, T)
    geo_side = 'right' if info['toe_sign'] > 0 else 'left'
    used_side = side if side in ('left', 'right') else geo_side
    Q, params = fit(Vc, Fc)
    ev = evaluate(Vc, Fc, Q)
    res = dict(dataset=dataset, name=name, side_label=side, side_geometry=geo_side, side_ok=(side in ('auto', geo_side)), side_used=used_side, canon=info, eval=ev, params=params, sec=time.time() - t0)
    json.dump(res, open(out_json, 'w'), indent=1)
    if save_mesh:
        np.savez_compressed(save_mesh, Q=Q.astype(np.float32), Vc=Vc.astype(np.float32), Fc=Fc.astype(np.int32))
    return res


if __name__ == '__main__':
    a = sys.argv
    r = run_one(a[1], a[2], a[3], a[4], float(a[5]), a[6], a[7] if len(a) > 7 else None)
    e = r['eval']
    print(r['name'], r['side_geometry'], f"cd {e['chamfer']:.2f} t2p {e['t2p_mean']:.2f} dFL {e['dFL']:+.2f} dFW {e['dFW']:+.2f} heel {e['heel_d']:+.2f} toe {e['toe_d']:+.2f} {r['sec']:.0f}s")
