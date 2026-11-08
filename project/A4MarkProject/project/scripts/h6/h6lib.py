"""H6: frozen-FIND 3D fitting diagnostic. Canonical frame: mm, floor z=0, z up, heel->toe +x (heel at x=0), medial +y."""
import os
import numpy as np, torch, trimesh

CK = os.environ.get('FIND_CKPT', 'FIND pretrained models/model_v1/model_best.pth')   # FIND model_v1 checkpoint (datasets/FIND zip)
HC = 100.0          # mm, crop height for the comparison
ZLO = 2.0           # mm, ignore the floor band
NZ_PLANTAR = -0.3   # surfaces facing down more than this are plantar (excluded: open-bottom scans have none)


def area_sample(V, F, n, seed=0):
    m = trimesh.Trimesh(V, F, process=False)
    P, fi = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.asarray(P), np.asarray(m.face_normals[fi])


def canonical(V, F, side=None, n=80000):
    """Rigid (possibly reflecting) map to the canonical frame. Returns T (4x4 acting on [x,y,z,1] rows), info."""
    V = np.asarray(V, float)
    P, N = area_sample(V, F, n)
    low = P[P[:, 2] < 10.0]
    c = low[:, :2].mean(0)
    w, U = np.linalg.eigh(np.cov((low[:, :2] - c).T))
    a = U[:, np.argmax(w)]
    leg = P[P[:, 2] > 60.0]
    if len(leg) > 50 and np.mean((leg[:, :2] - c) @ a) > 0:
        a = -a                     # the leg stands over the heel: heel -> toe is away from it
    b = np.array([-a[1], a[0]])
    u = (P[:, :2] - c) @ a
    v = (P[:, :2] - c) @ b
    sel = P[:, 2] < 50.0
    u0 = np.percentile(u[sel], 0.05)
    u1 = np.percentile(u[sel], 99.95)
    L = u1 - u0
    fu = (u - u0) / L
    band = sel & (fu > 0.6) & (fu < 0.8)
    v0 = 0.5 * (v[band].min() + v[band].max())
    v = v - v0
    fw = np.ptp(v[sel & (fu > 0.5) & (fu < 0.9)])
    # toe-line test: the medial half reaches further forward
    toe = sel & (fu > 0.75)
    pos = toe & (v > 0.1 * fw) & (v < 0.4 * fw)
    neg = toe & (v < -0.1 * fw) & (v > -0.4 * fw)
    toe_sign = 1.0 if u[pos].max() > u[neg].max() else -1.0
    toe_margin = float(u[pos].max() - u[neg].max())
    # arch test: midfoot contact points sit laterally
    mid = (fu > 0.3) & (fu < 0.55)
    cont = mid & (P[:, 2] < 3.0)
    arch_margin = float(np.mean(v[cont]) - 0.5 * (v[mid & sel].max() + v[mid & sel].min())) if cont.sum() > 20 else np.nan
    arch_sign = (-1.0 if arch_margin > 0 else 1.0) if np.isfinite(arch_margin) else np.nan
    med = toe_sign
    if side in ('left', 'right'):
        med = 1.0 if side == 'right' else -1.0     # a known side wins over the geometric tests (they are reported as checks)
    if side is not None:
        # medial +y wanted. In the (a, b, up) right-handed frame a right foot has its medial side at +b... decide by geometry, keep the label as a check
        pass
    R = np.zeros((3, 3))
    R[:, 0] = [a[0], a[1], 0]
    R[:, 1] = [b[0] * med, b[1] * med, 0]
    R[:, 2] = [0, 0, 1]
    T = np.eye(4)
    T[:3, :3] = R          # x_canon = (p - o) @ R
    o = np.array([c[0] + a[0] * u0 + b[0] * v0, c[1] + a[1] * u0 + b[1] * v0, 0.0])
    T[3, :3] = -o @ R
    handed = 'right' if med > 0 else 'left'   # with x forward, z up and medial +y: right-handed frame (det R = +1) <=> geometric right foot? checked below
    return T, dict(L=float(L), FW=float(fw), toe_sign=toe_sign, toe_margin=toe_margin, arch_margin=arch_margin, arch_sign=arch_sign, det=float(np.linalg.det(R)))


def apply(T, V):
    return np.asarray(V, float) @ T[:3, :3] + T[3, :3]


def fix_faces(F, T):
    return F[:, ::-1].copy() if np.linalg.det(T[:3, :3]) < 0 else F


class Find:
    def __init__(self, device='cpu'):
        ck = torch.load(CK, map_location=device, weights_only=False)
        sd, prm = ck['state_dict'], ck['params']
        self.tv = sd['template_verts'][0].float()
        self.tf = sd['template_faces'][0].long()
        torch.manual_seed(1)
        basis = torch.randn((3, int(prm['width']))) * float(prm['sigma'])
        basis = torch.stack(sorted(basis, key=lambda v: torch.linalg.vector_norm(v)))
        x = torch.cat([self.tv, torch.sin(2 * np.pi * (self.tv @ basis)), torch.cos(2 * np.pi * (self.tv @ basis))], -1)
        i = 0
        with torch.no_grad():
            while f'base.{i}.weight' in sd:
                x = torch.relu(torch.nn.functional.linear(x, sd[f'base.{i}.weight'], sd[f'base.{i}.bias']))
                i += 2
        self.feat = x                    # per-vertex base features: independent of the latents
        self.disp = []
        i = 0
        while f'mlp_disp.{i}.weight' in sd:
            self.disp.append((sd[f'mlp_disp.{i}.weight'].float(), sd[f'mlp_disp.{i}.bias'].float()))
            i += 2
        self.val_shape = sd['shapevec_val.data'].float()
        self.val_pose = sd['posevec_val.data'].float()
        self.val_reg = sd['reg_val.data'].float()

    def verts(self, shape, pose, reg, idx=None):
        f = self.feat if idx is None else self.feat[idx]
        tv = self.tv if idx is None else self.tv[idx]
        n = f.shape[0]
        x = torch.cat([f, shape.expand(n, -1), pose.expand(n, -1)], -1)
        for k, (w, b) in enumerate(self.disp):
            x = torch.nn.functional.linear(x, w, b)
            if k < len(self.disp) - 1:
                x = torch.relu(x)
        d = tv + 0.1 * torch.tanh(x)
        return (d * reg[6:9]) @ euler_xyz(reg[3:6]) + reg[:3]


def euler_xyz(e):
    mats = []
    for axis, ang in zip('XYZ', e):
        c, s = torch.cos(ang), torch.sin(ang)
        o, z = torch.ones_like(ang), torch.zeros_like(ang)
        if axis == 'X':
            m = torch.stack([o, z, z, z, c, -s, z, s, c])
        elif axis == 'Y':
            m = torch.stack([c, z, s, z, o, z, -s, z, c])
        else:
            m = torch.stack([c, -s, z, s, c, z, z, z, o])
        mats.append(m.reshape(3, 3))
    return mats[0] @ mats[1] @ mats[2]


def vertex_normals(V, F):
    m = trimesh.Trimesh(V, F, process=False)
    return np.asarray(m.vertex_normals)
