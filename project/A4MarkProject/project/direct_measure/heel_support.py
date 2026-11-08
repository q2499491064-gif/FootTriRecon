"""Support-function prior of the heel cap and its Gaussian conditioning on silhouette tangent planes (v3 experiment A4, experiment plan v3).

Frame of every function here ("scene frame"): x along the foot axis (heel -> toe), y to the left of it, z up; the rear of the heel is -x.

Support function of the heel cap on a direction grid centred on -axis: n(az, el) = (-cos el cos az, cos el sin az, sin el), azimuth and elevation -60..+60 deg
in 5 deg steps (25 x 25 = 625 directions), h(n) = max_v n.v over the cap vertices (cap: the part of the foot within 50 mm of the pternion along the axis and
between the floor and 0.20 FL, the heel-bone limit of the specification).  The caps are translation-normalised: pternion at x = 0, lateral mid-point of the cap at
y = 0, floor at z = 0.  A cap seen at the unknown translation t = (t_x, t_y, 0) has the support function h(n) + n.t, so t_x is the position of the pternion.

PPCA on the support functions of the training caps, h = mu + Phi c + eps, c ~ N(0, I), eps ~ N(0, s2 I) (s2 the residual variance of the discarded components),
and a linear Gaussian model for the observations of one capture: y_i = mu(n_i) + Phi(n_i) c + n_i.t + eps_i with a flat prior on t.

Observations are tangent planes of the silhouette cones.  A contour pixel gives a ray (camera centre C, direction d); the ray grazes the cap where
max over n perpendicular to d of (n.C - h(n)) = 0.  The literal reading of the plan takes n from the image tangent of the contour (the plane through C, the ray and the
contour tangent); at 0.7 mm per pixel the slope of a contour of +-1 px jitter is known to about 0.09 rad, which at a lever arm of 450 mm is 40 mm of offset, so it
carries no information (`tests/test_heel_support.py` shows it).  The conditioning here therefore uses the normal that the model itself assigns to the ray, n_i*,
the maximiser above (envelope theorem: the gradient of the tangency residual with respect to c and t is that of h at n_i*), and iterates until n_i* settles;
the linear model above is then exact for fixed n_i*.  The noise of an observation is the pixel jitter times depth / f (mm), correlated along the contour as the
jitter is (Gaussian kernel, correlation length corr_px in pixels of arc length), independent between views, plus the PPCA residual and a pixel quantisation term.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

AZ_DEG = np.arange(-60.0, 60.01, 5.0)
EL_DEG = np.arange(-60.0, 60.01, 5.0)
N_AZ, N_EL = len(AZ_DEG), len(EL_DEG)
CAP_AHEAD_MM = 50.0
CAP_Z_FRAC = 0.20
K_CHOICES = (3, 5, 8, 12)
QUANT_PX = 0.3                                    # pixel quantisation of a binary mask (uniform +-0.5 px has sd 0.29)


def grid_normals():
    """(N_EL, N_AZ, 3) unit normals of the direction grid (index [elevation, azimuth])."""
    az = np.radians(AZ_DEG)[None, :]
    el = np.radians(EL_DEG)[:, None]
    return np.stack([-np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el) * np.ones_like(az)], axis=-1)


GRID = grid_normals().reshape(-1, 3)


def cap_points(V, pternion, axis_xy, fl, lateral_mid=None, ahead_mm=CAP_AHEAD_MM, z_max=None):
    """Vertices of the heel cap in the translation-normalised frame of the axis `axis_xy` (heel -> toe), and the lateral mid-point used.
    V and pternion in one world frame with the floor at z = 0; the pternion's coordinate along the axis is the origin of x.
    The cap reaches `ahead_mm` along the axis and up to `z_max` (default CAP_Z_FRAC x `fl`) in height.  The toe cap (A4b) is the same call with the flipped axis, the acropodion in place of the
    pternion, ahead_mm = 40 and z_max = 30 mm."""
    a = np.asarray(axis_xy, float)
    a = a / np.linalg.norm(a)
    perp = np.array([-a[1], a[0]])
    x = (V[:, :2] - pternion[:2]) @ a
    y = (V[:, :2] - pternion[:2]) @ perp
    z = V[:, 2]
    keep = (x <= ahead_mm) & (x >= -10.0) & (z >= -0.5) & (z <= (CAP_Z_FRAC * fl if z_max is None else z_max))
    P = np.stack([x[keep], y[keep], z[keep]], 1)
    mid = 0.5 * (P[:, 1].min() + P[:, 1].max()) if lateral_mid is None else lateral_mid
    P[:, 1] -= mid
    return P, float(mid)


def support_function(P, normals=GRID, chunk=256):
    """h(n) = max_v n.v for every row of `normals` (m, 3), the points P (p, 3)."""
    out = np.empty(len(normals))
    for i in range(0, len(normals), chunk):
        out[i:i + chunk] = (normals[i:i + chunk] @ P.T).max(1)
    return out


def direction_coords(n):
    """Azimuth / elevation (deg) of unit vectors n (m, 3) in the direction grid's convention (azimuth 0 = straight behind)."""
    n = np.asarray(n, float)
    az = np.degrees(np.arctan2(n[:, 1], -n[:, 0]))
    el = np.degrees(np.arcsin(np.clip(n[:, 2], -1.0, 1.0)))
    return az, el


def interp_weights(n, margin_deg=0.0):
    """Bilinear weights of unit vectors n on the grid: (indices (m, 4), weights (m, 4), inside (m,)).  A direction is inside when its azimuth and elevation
    lie in the grid's range (shrunk by `margin_deg`); outside ones get clamped indices and must be masked by the caller."""
    az, el = direction_coords(n)
    inside = (np.abs(az) <= AZ_DEG[-1] - margin_deg) & (np.abs(el) <= EL_DEG[-1] - margin_deg)
    fa = np.clip((az - AZ_DEG[0]) / 5.0, 0.0, N_AZ - 1 - 1e-9)
    fe = np.clip((el - EL_DEG[0]) / 5.0, 0.0, N_EL - 1 - 1e-9)
    ia, ie = fa.astype(int), fe.astype(int)
    wa, we = fa - ia, fe - ie
    idx = np.stack([ie * N_AZ + ia, ie * N_AZ + ia + 1, (ie + 1) * N_AZ + ia, (ie + 1) * N_AZ + ia + 1], 1)
    w = np.stack([(1 - we) * (1 - wa), (1 - we) * wa, we * (1 - wa), we * wa], 1)
    return idx, w, inside


class PPCA:
    """Probabilistic PCA of support functions: mean mu (d,), loadings Phi_k = U_k sqrt(max(lambda - s2, 0)) so that c ~ N(0, I), residual variance s2_k per k
    (the mean of the discarded eigenvalues over the d directions).  Only the k_max leading eigenpairs are computed (Gram matrix of the centred rows); the trace
    gives the discarded sum."""

    def __init__(self, H, k_max=max(K_CHOICES)):
        H = np.asarray(H, float)
        self.n, self.d = H.shape
        self.mu = H.mean(0)
        X = H - self.mu
        G = X @ X.T / max(self.n - 1, 1)
        self.total = float(np.trace(G))
        k_max = min(k_max, self.n - 1)
        lam, U = eigh(G, subset_by_index=[self.n - k_max, self.n - 1])
        lam, U = lam[::-1], U[:, ::-1]
        self.lam = np.maximum(lam, 0.0)
        V = X.T @ U / np.sqrt(np.maximum(self.lam, 1e-12) * max(self.n - 1, 1))[None, :]
        self.V = V                                                  # (d, k_max) unit principal directions
        self.k_max = k_max

    def s2(self, k):
        return float(max(self.total - self.lam[:k].sum(), 0.0) / self.d)

    def loadings(self, k):
        s2 = self.s2(k)
        return self.V[:, :k] * np.sqrt(np.maximum(self.lam[:k] - s2, 0.0))[None, :]


def kernel_noise(s, sigma, corr_px, view):
    """Noise covariance of observations: Gaussian kernel of the arc length s (px) within a view, 0 between views; sigma (m,) in mm."""
    s = np.asarray(s, float)
    same = view[:, None] == view[None, :]
    ds = s[:, None] - s[None, :]
    return np.where(same, np.exp(-ds ** 2 / (4.0 * corr_px ** 2)), 0.0) * sigma[:, None] * sigma[None, :]


class Rays:
    """The tangent rays of one capture and everything about them that does not depend on the model: the circle of unit normals n perpendicular to each ray
    (one table entry per 1 deg and ray, only the entries inside the direction grid), their bilinear grid weights, n.C, the noise kernel."""

    def __init__(self, C, d, sigma_mm, s_arc, view, corr_px=15.0, step_deg=1.0, margin_deg=2.5):
        C, d = np.asarray(C, float), np.asarray(d, float)
        self.C, self.d, self.sigma, self.s_arc, self.view = C, d, np.asarray(sigma_mm, float), np.asarray(s_arc, float), np.asarray(view)
        self.m = m = len(C)
        ref = np.where(np.abs(d[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
        e1 = np.cross(d, ref)
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(d, e1)
        th = np.radians(np.arange(0.0, 360.0, step_deg))
        T = len(th)
        N = np.cos(th)[None, :, None] * e1[:, None, :] + np.sin(th)[None, :, None] * e2[:, None, :]
        flat = N.reshape(-1, 3)
        idx, w, inside = interp_weights(flat, margin_deg)
        keep = inside
        ray_of = np.repeat(np.arange(m), T)
        self.ray_of = ray_of[keep]
        self.idx, self.w, self.N = idx[keep], w[keep], flat[keep]
        self.nC = np.einsum('ij,ij->i', self.N, C[self.ray_of])
        self.counts = np.bincount(self.ray_of, minlength=m)
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        pos = np.arange(len(self.ray_of))
        theta_idx = np.tile(np.arange(T), m)[keep]
        nxt = np.r_[theta_idx[1:] - theta_idx[:-1], 0] == 1                    # next entry is the next angle of the same arc
        same_ray = np.r_[self.ray_of[1:] == self.ray_of[:-1], False]
        self.has_next = nxt & same_ray
        self.has_prev = np.r_[False, self.has_next[:-1]]
        self.pos = pos
        self.kernel = np.where(self.view[:, None] == self.view[None, :], np.exp(-(self.s_arc[:, None] - self.s_arc[None, :]) ** 2 / (4.0 * corr_px ** 2)), 0.0)

    def best(self, mu, Phi, c, t):
        """Maximiser of n.C - h_model(n) per ray among the table entries: (n* (m, 3), maximum (m,), valid (m,)).  A maximum at the end of an arc of allowed angles
        (the edge of the direction grid) is not a tangent point of the model and is marked invalid."""
        hg = mu + (Phi @ c if Phi.shape[1] else 0.0)
        hmod = (self.w * hg[self.idx]).sum(1) + self.N[:, 0] * t[0] + self.N[:, 1] * t[1] + self.N[:, 2] * t[2]
        g = self.nC - hmod
        have = self.counts > 0
        st = self.starts[have]
        gmax = np.full(self.m, -np.inf)
        gmax[have] = np.maximum.reduceat(g, st)
        rep = np.repeat(gmax, self.counts)
        first = np.full(self.m, -1)
        cand = np.where(g >= rep, self.pos, np.iinfo(np.int64).max)
        first[have] = np.minimum.reduceat(cand, st)
        valid = first >= 0
        j = np.where(valid, first, 0)
        valid &= self.has_next[j] & self.has_prev[j]
        gm, gp = g[np.maximum(j - 1, 0)], g[np.minimum(j + 1, len(g) - 1)]
        den = gm - 2 * g[j] + gp
        off = np.where(valid & (den < -1e-12), 0.5 * (gm - gp) / np.where(den < -1e-12, den, 1.0), 0.0)
        off = np.clip(off, -1.0, 1.0)
        n0, nm, np_ = self.N[j], self.N[np.maximum(j - 1, 0)], self.N[np.minimum(j + 1, len(g) - 1)]
        n_star = n0 + np.where(off[:, None] >= 0, off[:, None] * (np_ - n0), -off[:, None] * (nm - n0))
        n_star /= np.maximum(np.linalg.norm(n_star, axis=1, keepdims=True), 1e-12)
        return n_star, gmax, valid


def condition(rays, ppca, k, free_z=False, t0=(0.0, 0.0), n_iter=6, tol=0.02, prior_t=None, nugget_px=QUANT_PX):
    """Posterior of the cap shape coefficients c and the translation t = (t_x, t_y) given the tangent rays of a capture.  Returns dict(t_x, sd_tx, t, c, n_used, iterations,
    converged, gap_rms).  `free_z`: also leave t_z free (ablation 'ground constraint off').  `prior_t`: optional (mean (2,), sd (2,)) Gaussian prior of t instead of the flat one."""
    Phi = ppca.loadings(k)
    mu = ppca.mu
    s2 = ppca.s2(k)
    c = np.zeros(k)
    t = np.array([t0[0], t0[1], 0.0], float)
    nt = 3 if free_z else 2
    out = dict(converged=False, iterations=0, n_used=0)
    for it in range(n_iter):
        n_star, gap, valid = rays.best(mu, Phi, c, t)
        if valid.sum() < max(6, k // 2 + 3):
            return dict(t_x=np.nan, sd_tx=np.nan, t=np.full(2, np.nan), c=c, error='too few valid rays', gap_rms=np.nan, **{kk: out[kk] for kk in ('converged', 'iterations', 'n_used')})
        idx, w, _ = interp_weights(n_star)
        mu_n = (w * mu[idx]).sum(1)
        Phi_n = np.einsum('mjk,mj->mk', Phi[idx], w)
        y = np.einsum('ij,ij->i', n_star, rays.C) - mu_n
        A = np.hstack([Phi_n, n_star[:, :nt]])
        v = valid
        Av, yv = A[v], y[v]
        sg = rays.sigma[v]
        S = rays.kernel[np.ix_(v, v)] * np.outer(sg, sg) + np.diag(s2 + (nugget_px * sg) ** 2)
        cf = cho_factor(S, lower=True)
        SiA, Siy = cho_solve(cf, Av), cho_solve(cf, yv)
        P = np.zeros((k + nt, k + nt))
        P[:k, :k] = np.eye(k)
        rhs = Av.T @ Siy
        if prior_t is not None:
            pm, ps = np.asarray(prior_t[0], float), np.asarray(prior_t[1], float)
            P[k:k + 2, k:k + 2] += np.diag(1.0 / ps ** 2)
            rhs[k:k + 2] += pm / ps ** 2
        cov = np.linalg.inv(P + Av.T @ SiA)
        th = cov @ rhs
        t_new = np.r_[th[k:k + 2], th[k + 2] if free_z else 0.0]
        delta = abs(t_new[0] - t[0])
        c, t = th[:k], t_new
        out.update(iterations=it + 1, n_used=int(v.sum()))
        if delta < tol and it > 0:
            out['converged'] = True
            break
    return dict(t_x=float(t[0]), sd_tx=float(np.sqrt(cov[k, k])), t=t[:2].copy(), c=c, gap_rms=float(np.sqrt(np.mean(gap[valid] ** 2))), **out)
